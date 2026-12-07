"""Eclipse SUMO + TraCI bridge connecting SUMO pedestrians/obstacles to CV + Voice + Sign drone control."""

from __future__ import annotations

import argparse
import math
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
from sim_world.world import SimWorld, detect_person_from_fpv
from sumo_sim.scenario_gen import find_sumo_binary, generate_sumo_scenario
from ui.hud import HAND_CONNECTIONS


def _drone_polygon_shape(x: float, y: float, yaw_deg: float, size: float = 1.1) -> list[tuple[float, float]]:
    """Return diamond/arrow polygon coordinates representing the drone in SUMO."""
    yaw = math.radians(yaw_deg)
    pts_local = [
        (size * 1.3, 0.0),
        (-size * 0.7, size * 0.85),
        (-size * 0.35, 0.0),
        (-size * 0.7, -size * 0.85),
    ]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + lx * c - ly * s, y + lx * s + ly * c) for lx, ly in pts_local]


def _fov_polygon_shape(x: float, y: float, yaw_deg: float, dist: float = 9.0, half_fov_deg: float = 28.0) -> list[tuple[float, float]]:
    a1 = math.radians(yaw_deg - half_fov_deg)
    a2 = math.radians(yaw_deg + half_fov_deg)
    return [
        (x, y),
        (x + math.cos(a1) * dist, y + math.sin(a1) * dist),
        (x + math.cos(a2) * dist, y + math.sin(a2) * dist),
    ]


class SumoDroneSimulator:
    """Runs Eclipse SUMO via TraCI while steering the drone with CV, voice, signs, and avoidance."""

    def __init__(
        self,
        cfg: dict[str, Any],
        num_obstacles: int = 12,
        seed: int = 42,
        gui: bool = True,
        use_webcam_signs: bool = True,
        show_fpv_window: bool = True,
    ) -> None:
        self.cfg = cfg
        self.gui = gui
        self.use_webcam_signs = use_webcam_signs
        self.show_fpv_window = show_fpv_window

        self.sumocfg_path, self.obstacles, self.drone_spawn = generate_sumo_scenario(
            num_obstacles=num_obstacles,
            seed=seed,
        )

        safety_cfg = cfg.get("safety", {})
        servo_cfg = cfg.get("visual_servo", {})
        limits = SafetyLimits(
            max_vx=float(safety_cfg.get("max_vx", 2.2)),
            max_vy=float(safety_cfg.get("max_vy", 2.2)),
            max_vz=float(safety_cfg.get("max_vz", 0.6)),
            max_yaw_rate=float(safety_cfg.get("max_yaw_rate", 60.0)),
            low_battery_pct=float(safety_cfg.get("low_battery_pct", 15.0)),
            takeoff_altitude_m=float(cfg.get("backend", {}).get("takeoff_altitude_m", 1.5)),
        )
        self.state_machine = FlightStateMachine(limits=limits)
        self.arbiter = CommandArbiter(
            self.state_machine,
            operator_lockout_ms=int(safety_cfg.get("operator_lockout_ms", 1500)),
        )
        self.visual_servo = VisualServoController(
            VisualServoSettings(
                target_classes=("person",),
                target_height_ratio=float(servo_cfg.get("target_height_ratio", 0.36)),
                deadband=float(servo_cfg.get("deadband", 0.06)),
                kp_yaw=float(servo_cfg.get("kp_yaw", 45.0)),
                kd_yaw=float(servo_cfg.get("kd_yaw", 6.0)),
                kp_vz=float(servo_cfg.get("kp_vz", 0.65)),
                kp_vx=float(servo_cfg.get("kp_vx", 1.8)),
                coast_ms=int(servo_cfg.get("coast_ms", 500)),
                lost_hover_ms=int(servo_cfg.get("lost_hover_ms", 4000)),
            )
        )
        self.avoider = ObstacleAvoider(drone_radius=0.5, influence_dist=2.4, max_speed=limits.max_vx)
        self.backend = SimWebcamBackend()
        self.backend.get_telemetry().x = self.drone_spawn[0]
        self.backend.get_telemetry().y = self.drone_spawn[1]

        self.fpv_world = SimWorld(arena_half_size=80.0, num_obstacles=0, seed=seed)
        self.fpv_world.obstacles = list(self.obstacles)
        self.fpv_tracker = SimpleIoUTracker(iou_threshold=0.2, max_missed=10)
        self.gesture_detector = GestureDetector(cfg.get("gesture", {}))
        self.voice_listener = VoiceListener(cfg.get("voice", {}), safety_cfg=safety_cfg)
        self._webcam: CameraStream | None = None

    def _apply_decision(self, dec: StateDecision) -> AvoidanceResult:
        tel = self.backend.get_telemetry()
        avoid = self.avoider.filter_velocity(
            0.0, 0.0, 0.0, 0.0,
            tel.x, tel.y, tel.z, tel.yaw_deg,
            self.obstacles,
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
                dec.vx, dec.vy, dec.vz, dec.yaw_rate,
                tel.x, tel.y, tel.z, tel.yaw_deg,
                self.obstacles,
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
        elif key in (ord("f"), ord("F")):
            if self.state_machine.state == FlightState.FOLLOW_TARGET:
                self.arbiter.submit(DroneCommand(CommandAction.FOLLOW_STOP, CommandSource.OVERRIDE))
            else:
                self.arbiter.submit(DroneCommand(CommandAction.FOLLOW_START, CommandSource.OVERRIDE, params={"target_class": "person"}))
        elif key in (ord("w"), ord("W")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": 1.2}, ttl_ms=350))
        elif key in (ord("s"), ord("S")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": -1.2}, ttl_ms=350))
        elif key in (ord("a"), ord("A")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vy": -1.2}, ttl_ms=350))
        elif key in (ord("d"), ord("D")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vy": 1.2}, ttl_ms=350))
        return True

    def run(
        self,
        max_frames: int | None = None,
        scripted_demo: bool = False,
    ) -> dict[str, Any]:
        import traci  # type: ignore

        sumo_bin = find_sumo_binary(gui=self.gui)
        sumo_cmd = [sumo_bin, "-c", str(self.sumocfg_path)]
        if self.gui:
            sumo_cmd.extend(["--start", "--quit-on-end"])

        traci.start(sumo_cmd)
        self.backend.connect()
        self.voice_listener.start()

        if self.use_webcam_signs and self.show_fpv_window:
            cam_cfg = self.cfg.get("camera", {})
            cam = CameraStream(
                source=cam_cfg.get("source", 0),
                width=480,
                height=360,
                flip_horizontal=bool(cam_cfg.get("flip_horizontal", True)),
            )
            if cam.open():
                self._webcam = cam

        # Create drone visuals inside SUMO
        tel = self.backend.get_telemetry()
        traci.polygon.add(
            "drone_fov",
            _fov_polygon_shape(tel.x, tel.y, tel.yaw_deg),
            color=(90, 200, 255, 70),
            fill=True,
            polygonType="drone_fov",
            layer=4,
        )
        traci.polygon.add(
            "drone_body",
            _drone_polygon_shape(tel.x, tel.y, tel.yaw_deg),
            color=(0, 230, 140, 255),
            fill=True,
            polygonType="drone",
            layer=5,
        )
        traci.poi.add("drone_poi", tel.x, tel.y, color=(0, 255, 170, 255), poiType="DRONE", layer=6)

        text_queue: queue.Queue[str] = queue.Queue()
        stop_stdin = threading.Event()
        if self.show_fpv_window and sys.stdin and sys.stdin.isatty():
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

        print(f"[SumoDrone] Connected to {sumo_bin} | obstacles={len(self.obstacles)}")
        if self.show_fpv_window:
            print("[SumoDrone] Press [O] Takeoff, [F] Follow SUMO Person, [L] Land, [X] E-STOP, [Q] Quit")

        dt = 0.05
        frames = 0
        t0_ms = now_ms()
        last_person_xy = (self.drone_spawn[0] + 6.0, self.drone_spawn[1] + 2.0)

        try:
            while max_frames is None or frames < max_frames:
                traci.simulationStep()
                cur_ms = t0_ms + int(frames * dt * 1000)

                if scripted_demo:
                    if frames == 5:
                        self.voice_listener.submit_text("aero takeoff", current_ms=cur_ms)
                    elif frames == 20:
                        self.voice_listener.submit_text("aero follow me", current_ms=cur_ms)
                    elif frames == 150:
                        self.voice_listener.submit_text("aero move left", current_ms=cur_ms)
                    elif frames == 180:
                        self.voice_listener.submit_text("aero land", current_ms=cur_ms)

                # Read SUMO pedestrian position
                active_persons = traci.person.getIDList()
                if "target_person" in active_persons:
                    px, py = traci.person.getPosition("target_person")
                    last_person_xy = (float(px), float(py))
                self.fpv_world.person.x, self.fpv_world.person.y = last_person_xy
                self.fpv_world.person.walk_phase += dt * 7.5

                # Aim drone toward person on takeoff if disarmed->takeoff just happened
                if frames == 1:
                    dx_p = last_person_xy[0] - tel.x
                    dy_p = last_person_xy[1] - tel.y
                    self.backend.get_telemetry().yaw_deg = math.degrees(math.atan2(dy_p, dx_p)) % 360.0

                while not text_queue.empty():
                    phrase = text_queue.get_nowait()
                    if phrase:
                        self.voice_listener.submit_text(phrase, current_ms=cur_ms)

                for v_cmd in self.voice_listener.poll():
                    self.arbiter.submit(v_cmd)

                webcam_frame = None
                hands = []
                gesture_event = None
                if self._webcam is not None:
                    ok_w, wf = self._webcam.read()
                    if ok_w and wf is not None:
                        webcam_frame = wf
                        s_cmd, gesture_event, hands = self.gesture_detector.process(
                            wf,
                            follow_active=(self.state_machine.state == FlightState.FOLLOW_TARGET),
                            current_ms=cur_ms,
                        )
                        if s_cmd is not None:
                            self.arbiter.submit(s_cmd)

                tel = self.backend.get_telemetry()
                fpv_frame = self.fpv_world.render_drone_fpv(tel.x, tel.y, max(tel.z, 0.4), tel.yaw_deg, 640, 480)
                detections = detect_person_from_fpv(fpv_frame, self.fpv_tracker)

                locked_target = None
                if self.state_machine.state == FlightState.FOLLOW_TARGET:
                    cv_cmd, locked_target = self.visual_servo.compute(detections, 640, 480, current_ms=cur_ms)
                    if cv_cmd is not None:
                        self.arbiter.submit(cv_cmd)
                else:
                    self.visual_servo.reset()

                self.backend.step(dt)
                tel = self.backend.get_telemetry()
                decisions = self.arbiter.step(tel.battery_pct, tel.z, current_ms=cur_ms)
                avoid = self.avoider.filter_velocity(
                    tel.vx, tel.vy, tel.vz, tel.yaw_rate,
                    tel.x, tel.y, tel.z, tel.yaw_deg,
                    self.obstacles,
                )
                for dec in decisions:
                    avoid = self._apply_decision(dec)

                tel = self.backend.get_telemetry()
                if tel.armed and self.state_machine.state in {FlightState.FOLLOW_TARGET, FlightState.MANUAL_MOVE}:
                    avoid = self.avoider.filter_velocity(
                        tel.vx, tel.vy, tel.vz, tel.yaw_rate,
                        tel.x, tel.y, tel.z, tel.yaw_deg,
                        self.obstacles,
                    )
                    if avoid.avoidance_active:
                        self.backend.set_velocity(avoid.vx, avoid.vy, avoid.vz, avoid.yaw_rate)

                # Update drone polygon in SUMO-GUI
                tel = self.backend.get_telemetry()
                traci.polygon.setShape("drone_body", _drone_polygon_shape(tel.x, tel.y, tel.yaw_deg))
                traci.polygon.setShape("drone_fov", _fov_polygon_shape(tel.x, tel.y, tel.yaw_deg))
                traci.poi.setPosition("drone_poi", tel.x, tel.y)

                if self.show_fpv_window:
                    # Overlay CV box, state, and webcam sign PiP onto FPV view
                    for det in detections:
                        x1, y1, x2, y2 = det.bbox
                        is_locked = locked_target is not None and det.track_id == locked_target.track_id
                        col = (40, 240, 120) if is_locked else (255, 190, 60)
                        cv2.rectangle(fpv_frame, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(fpv_frame, f"person#{det.track_id} {det.confidence:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

                    cv2.rectangle(fpv_frame, (0, 0), (640, 56), (18, 22, 28), -1)
                    cv2.putText(
                        fpv_frame,
                        f"SUMO DRONE FPV | {self.state_machine.state.value} | ALT={tel.z:.1f}m | CLR={avoid.min_clearance_m:.1f}m",
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (120, 235, 255),
                        1,
                    )
                    cv2.putText(
                        fpv_frame,
                        f"VOICE: {self.voice_listener.last_transcript or '-'} | SIGN: {gesture_event.sign if gesture_event else 'NONE'}",
                        (10, 44),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (180, 245, 180),
                        1,
                    )
                    if webcam_frame is not None:
                        pip = cv2.resize(webcam_frame, (150, 100))
                        for hand in hands:
                            pts = [(int(px * 150), int(py * 100)) for px, py in hand.landmarks]
                            for a, b in HAND_CONNECTIONS:
                                if a < len(pts) and b < len(pts):
                                    cv2.line(pip, pts[a], pts[b], (255, 200, 60), 1)
                        fpv_frame[370:470, 10:160] = pip

                    cv2.imshow("SUMO Drone Onboard FPV + Signs", fpv_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and not self._handle_key(key):
                        break
                frames += 1
        finally:
            stop_stdin.set()
            self.voice_listener.stop()
            self.gesture_detector.close()
            if self._webcam is not None:
                self._webcam.close()
            self.backend.disconnect()
            if self.show_fpv_window:
                cv2.destroyAllWindows()
            try:
                traci.close()
            except Exception:
                pass

        final_tel = self.backend.get_telemetry()
        return {
            "frames": frames,
            "final_state": self.state_machine.state.value,
            "final_pose": (final_tel.x, final_tel.y, final_tel.z, final_tel.yaw_deg),
            "person_xy": last_person_xy,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Eclipse SUMO + TraCI Drone CV/Voice/Sign Simulator")
    parser.add_argument("--config", default="config/default.yaml", help="Config YAML file")
    parser.add_argument("--obstacles", type=int, default=12, help="Number of random obstacle polygons")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for obstacles")
    parser.add_argument("--headless", action="store_true", help="Run SUMO CLI (sumo) without GUI windows")
    parser.add_argument("--no-fpv-window", action="store_true", help="Show only SUMO-GUI without OpenCV FPV window")
    parser.add_argument("--no-webcam", action="store_true", help="Disable webcam hand-sign PiP")
    parser.add_argument("--scripted-demo", action="store_true", help="Run scripted takeoff->follow->override->land")
    parser.add_argument("--frames", type=int, default=None, help="Stop after N SUMO steps")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sim = SumoDroneSimulator(
        cfg=cfg,
        num_obstacles=args.obstacles,
        seed=args.seed,
        gui=not args.headless,
        use_webcam_signs=not args.no_webcam,
        show_fpv_window=not args.headless and not args.no_fpv_window,
    )
    summary = sim.run(max_frames=args.frames, scripted_demo=args.scripted_demo)
    print(f"[SumoDrone] Summary: {summary}")


if __name__ == "__main__":
    main()
