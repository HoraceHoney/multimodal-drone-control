"""Interactive visual simulator featuring a drone, walking person, random obstacles, CV, voice, and signs."""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import cv2

from backends.sim_webcam import SimWebcamBackend
from core.arbiter import CommandArbiter
from core.commands import (
    CommandAction,
    CommandSource,
    DroneCommand,
    FlightState,
    Priority,
    now_ms,
)
from core.obstacle_avoidance import AvoidanceResult, ObstacleAvoider
from core.state_machine import FlightStateMachine, SafetyLimits, StateDecision
from core.visual_servo import VisualServoController, VisualServoSettings
from main import load_config
from perception.camera import CameraStream
from perception.gesture_detector import GestureDetector
from perception.object_detector import SimpleIoUTracker
from perception.voice_listener import VoiceListener
from sim_world.renderer import SimViewportRenderer
from sim_world.world import SimWorld, detect_person_from_fpv


class InteractiveSimulator:
    """Runs the live split-screen drone + person + random obstacles simulation."""

    def __init__(
        self,
        cfg: dict[str, Any],
        num_obstacles: int = 8,
        seed: int | None = None,
        use_webcam_signs: bool = True,
    ) -> None:
        self.cfg = cfg
        safety_cfg = cfg.get("safety", {})
        servo_cfg = cfg.get("visual_servo", {})

        limits = SafetyLimits(
            max_vx=float(safety_cfg.get("max_vx", 0.85)),
            max_vy=float(safety_cfg.get("max_vy", 0.85)),
            max_vz=float(safety_cfg.get("max_vz", 0.5)),
            max_yaw_rate=float(safety_cfg.get("max_yaw_rate", 45.0)),
            low_battery_pct=float(safety_cfg.get("low_battery_pct", 15.0)),
            takeoff_altitude_m=float(cfg.get("backend", {}).get("takeoff_altitude_m", 1.2)),
        )
        self.state_machine = FlightStateMachine(limits=limits)
        self.arbiter = CommandArbiter(
            self.state_machine,
            operator_lockout_ms=int(safety_cfg.get("operator_lockout_ms", 1500)),
        )
        self.visual_servo = VisualServoController(
            VisualServoSettings(
                target_classes=("person",),
                target_height_ratio=float(servo_cfg.get("target_height_ratio", 0.44)),
                deadband=float(servo_cfg.get("deadband", 0.06)),
                kp_yaw=float(servo_cfg.get("kp_yaw", 42.0)),
                kd_yaw=float(servo_cfg.get("kd_yaw", 6.0)),
                kp_vz=float(servo_cfg.get("kp_vz", 0.65)),
                kp_vx=float(servo_cfg.get("kp_vx", 1.2)),
                coast_ms=int(servo_cfg.get("coast_ms", 500)),
                lost_hover_ms=int(servo_cfg.get("lost_hover_ms", 3500)),
            )
        )
        self.avoider = ObstacleAvoider(max_speed=limits.max_vx)
        self.world = SimWorld(arena_half_size=6.5, num_obstacles=num_obstacles, seed=seed)
        self.fpv_tracker = SimpleIoUTracker(iou_threshold=0.25, max_missed=10)
        self.backend = SimWebcamBackend()
        self.viewport = SimViewportRenderer()
        self.gesture_detector = GestureDetector(cfg.get("gesture", {}))
        self.voice_listener = VoiceListener(cfg.get("voice", {}), safety_cfg=safety_cfg)
        self.use_webcam_signs = use_webcam_signs
        self._webcam: CameraStream | None = None

    def _apply_decision(self, dec: StateDecision) -> AvoidanceResult:
        tel = self.backend.get_telemetry()
        avoid = self.avoider.filter_velocity(
            vx=0.0,
            vy=0.0,
            vz=0.0,
            yaw_rate=0.0,
            drone_x=tel.x,
            drone_y=tel.y,
            drone_z=tel.z,
            drone_yaw_deg=tel.yaw_deg,
            obstacles=self.world.obstacles,
        )
        if not dec.accepted:
            return avoid

        if dec.backend_call == "takeoff":
            self.backend.takeoff(self.state_machine.limits.takeoff_altitude_m)
        elif dec.backend_call == "land":
            self.backend.land()
        elif dec.backend_call == "hover":
            self.backend.hover()
        elif dec.backend_call == "estop":
            self.backend.emergency_stop()
        elif dec.backend_call == "velocity":
            avoid = self.avoider.filter_velocity(
                vx=dec.vx,
                vy=dec.vy,
                vz=dec.vz,
                yaw_rate=dec.yaw_rate,
                drone_x=tel.x,
                drone_y=tel.y,
                drone_z=tel.z,
                drone_yaw_deg=tel.yaw_deg,
                obstacles=self.world.obstacles,
            )
            self.backend.set_velocity(avoid.vx, avoid.vy, avoid.vz, avoid.yaw_rate)
        return avoid

    def _handle_key(self, key: int) -> bool:
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("x"), ord("X")):
            self.arbiter.submit(DroneCommand(CommandAction.ESTOP, CommandSource.OVERRIDE, priority=Priority.ESTOP))
        elif key in (ord("r"), ord("R")):
            self.state_machine.reset_from_estop()
        elif key in (ord("o"), ord("O")):
            self.arbiter.submit(DroneCommand(CommandAction.TAKEOFF, CommandSource.OVERRIDE))
        elif key in (ord("l"), ord("L")):
            self.arbiter.submit(DroneCommand(CommandAction.LAND, CommandSource.OVERRIDE))
        elif key in (ord("h"), ord("H")):
            self.arbiter.submit(DroneCommand(CommandAction.HOVER, CommandSource.OVERRIDE))
        elif key in (ord("n"), ord("N")):
            self.world.generate_random_obstacles()
            self.world.reset_stats()
        elif key in (ord("p"), ord("P")):
            self.world.person.paused = not self.world.person.paused
        elif key in (ord("f"), ord("F")):
            if self.state_machine.state == FlightState.FOLLOW_TARGET:
                self.arbiter.submit(DroneCommand(CommandAction.FOLLOW_STOP, CommandSource.OVERRIDE))
            else:
                self.arbiter.submit(DroneCommand(CommandAction.FOLLOW_START, CommandSource.OVERRIDE, params={"target_class": "person"}))
        elif key in (ord("w"), ord("W")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": 0.6}, ttl_ms=350))
        elif key in (ord("s"), ord("S")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": -0.6}, ttl_ms=350))
        elif key in (ord("a"), ord("A")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vy": -0.6}, ttl_ms=350))
        elif key in (ord("d"), ord("D")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vy": 0.6}, ttl_ms=350))
        return True

    def run(
        self,
        headless: bool = False,
        max_frames: int | None = None,
        scripted_demo: bool = False,
        save_video_path: str | None = None,
    ) -> dict[str, Any]:
        self.backend.connect()
        self.voice_listener.start()

        if self.use_webcam_signs and not headless:
            cam_cfg = self.cfg.get("camera", {})
            cam = CameraStream(
                source=cam_cfg.get("source", 0),
                width=640,
                height=480,
                flip_horizontal=bool(cam_cfg.get("flip_horizontal", True)),
            )
            if cam.open():
                self._webcam = cam

        text_queue: queue.Queue[str] = queue.Queue()
        stop_stdin = threading.Event()
        if not headless and sys.stdin and sys.stdin.isatty():
            def _stdin_loop() -> None:
                while not stop_stdin.is_set():
                    try:
                        line = sys.stdin.readline()
                    except Exception:
                        break
                    if not line:
                        break
                    text_queue.put(line.strip())

            threading.Thread(target=_stdin_loop, daemon=True).start()

        writer: cv2.VideoWriter | None = None
        if save_video_path:
            out_p = Path(save_video_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(out_p), fourcc, 20.0, (1280, 660))

        print(
            f"[DroneSim] Started | obstacles={len(self.world.obstacles)}, "
            f"webcam_signs={'ON' if self._webcam else 'OFF'}, voice={self.voice_listener.active_engine}"
        )
        if not headless:
            print("[DroneSim] Press [O] Takeoff -> [F] Follow Person -> [N] Randomize Obstacles, or type 'aero takeoff' in terminal.")

        dt = 0.05
        frames = 0
        t0_ms = now_ms()
        rotor_phase = 0.0
        window_name = "Drone CV + Voice + Sign 3D Simulator"

        try:
            while max_frames is None or frames < max_frames:
                loop_start = time.monotonic()
                cur_ms = t0_ms + int(frames * dt * 1000) if headless else now_ms()

                # Optional scripted showcase actions (for demo recording/verification)
                if scripted_demo:
                    if frames == 5:
                        self.voice_listener.submit_text("aero takeoff", current_ms=cur_ms)
                    elif frames == 25:
                        self.voice_listener.submit_text("aero follow me", current_ms=cur_ms)
                    elif frames == 180:
                        self.voice_listener.submit_text("aero move left", current_ms=cur_ms)
                    elif frames == 220:
                        self.voice_listener.submit_text("aero land", current_ms=cur_ms)

                while not text_queue.empty():
                    phrase = text_queue.get_nowait()
                    if phrase:
                        self.voice_listener.submit_text(phrase, current_ms=cur_ms)

                for voice_cmd in self.voice_listener.poll():
                    self.arbiter.submit(voice_cmd)

                webcam_frame = None
                hands = []
                gesture_event = None
                if self._webcam is not None:
                    ok_w, wf = self._webcam.read()
                    if ok_w and wf is not None:
                        webcam_frame = wf
                        sign_cmd, gesture_event, hands = self.gesture_detector.process(
                            wf,
                            follow_active=(self.state_machine.state == FlightState.FOLLOW_TARGET),
                            current_ms=cur_ms,
                        )
                        if sign_cmd is not None:
                            self.arbiter.submit(sign_cmd)

                tel = self.backend.get_telemetry()
                fpv_raw = self.world.render_drone_fpv(tel.x, tel.y, max(tel.z, 0.35), tel.yaw_deg, 640, 520)
                detections = detect_person_from_fpv(fpv_raw, self.fpv_tracker)

                locked_target = None
                if self.state_machine.state == FlightState.FOLLOW_TARGET:
                    cv_cmd, locked_target = self.visual_servo.compute(detections, 640, 520, current_ms=cur_ms)
                    if cv_cmd is not None:
                        self.arbiter.submit(cv_cmd)
                else:
                    self.visual_servo.reset()

                self.backend.step(dt)
                tel = self.backend.get_telemetry()
                self.world.step(dt, tel.x, tel.y, tel.z, tel.armed)

                decisions = self.arbiter.step(tel.battery_pct, tel.z, current_ms=cur_ms)
                avoid = self.avoider.filter_velocity(
                    tel.vx, tel.vy, tel.vz, tel.yaw_rate,
                    tel.x, tel.y, tel.z, tel.yaw_deg, self.world.obstacles,
                )
                for dec in decisions:
                    avoid = self._apply_decision(dec)

                # Continuous avoidance protection even while holding last velocity between ticks
                tel = self.backend.get_telemetry()
                if tel.armed and self.state_machine.state in {FlightState.FOLLOW_TARGET, FlightState.MANUAL_MOVE}:
                    avoid = self.avoider.filter_velocity(
                        tel.vx, tel.vy, tel.vz, tel.yaw_rate,
                        tel.x, tel.y, tel.z, tel.yaw_deg, self.world.obstacles,
                    )
                    if avoid.avoidance_active:
                        self.backend.set_velocity(avoid.vx, avoid.vy, avoid.vz, avoid.yaw_rate)

                tel = self.backend.get_telemetry()
                tel.state = self.state_machine.state
                tel.last_action = self.state_machine.last_action_label
                if self.voice_listener.last_transcript:
                    tel.last_voice = self.voice_listener.last_transcript
                if gesture_event is not None:
                    tel.last_sign = gesture_event.sign

                rotor_phase = (rotor_phase + (0.65 if tel.armed else 0.0)) % 6.283
                canvas = self.viewport.render(
                    fpv_raw=fpv_raw,
                    world=self.world,
                    telemetry=tel,
                    detections=detections,
                    locked_target=locked_target,
                    avoidance=avoid,
                    webcam_frame=webcam_frame,
                    hands=hands,
                    gesture_event=gesture_event,
                    voice_engine=self.voice_listener.active_engine,
                    rotor_phase=rotor_phase,
                )

                if writer is not None:
                    writer.write(canvas)

                if not headless:
                    cv2.imshow(window_name, canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and not self._handle_key(key):
                        break
                    elapsed = time.monotonic() - loop_start
                    if elapsed < dt:
                        time.sleep(dt - elapsed)

                frames += 1
        finally:
            stop_stdin.set()
            if writer is not None:
                writer.release()
            self.voice_listener.stop()
            self.gesture_detector.close()
            if self._webcam is not None:
                self._webcam.close()
            self.backend.disconnect()
            if not headless:
                cv2.destroyAllWindows()

        final_tel = self.backend.get_telemetry()
        return {
            "frames": frames,
            "final_state": self.state_machine.state.value,
            "collisions": self.world.collision_count,
            "trail_points": len(self.world.drone_trail),
            "final_pose": (final_tel.x, final_tel.y, final_tel.z, final_tel.yaw_deg),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3D Drone + Person + Random Obstacles Simulator")
    parser.add_argument("--config", default="config/default.yaml", help="Config YAML file")
    parser.add_argument("--obstacles", type=int, default=8, help="Number of random obstacles")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for obstacle layout")
    parser.add_argument("--no-webcam", action="store_true", help="Disable webcam hand-sign PiP")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--scripted-demo", action="store_true", help="Run scripted takeoff->follow->override->land sequence")
    parser.add_argument("--frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--save-video", default=None, help="Save rendered simulator video (.avi)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sim = InteractiveSimulator(
        cfg=cfg,
        num_obstacles=args.obstacles,
        seed=args.seed,
        use_webcam_signs=not args.no_webcam,
    )
    summary = sim.run(
        headless=args.headless,
        max_frames=args.frames,
        scripted_demo=args.scripted_demo,
        save_video_path=args.save_video,
    )
    print(f"[DroneSim] Summary: {summary}")


if __name__ == "__main__":
    main()
