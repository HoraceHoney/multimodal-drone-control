"""Main entry point orchestrating CV detection, hand signs, voice commands, arbitration, and flight."""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import cv2
import yaml

from backends.base import DroneBackend, create_backend
from core.arbiter import CommandArbiter
from core.commands import (
    CommandAction,
    CommandSource,
    DroneCommand,
    FlightState,
    Priority,
    now_ms,
)
from core.state_machine import FlightStateMachine, SafetyLimits, StateDecision
from core.visual_servo import VisualServoController, VisualServoSettings
from perception.camera import create_camera
from perception.gesture_detector import GestureDetector
from perception.object_detector import ObjectDetector
from perception.voice_listener import VoiceListener
from ui.hud import HudRenderer


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class DroneApp:
    """Connects perception, command arbitration, visual servoing, backend, and HUD."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        safety_cfg = cfg.get("safety", {})
        backend_cfg = cfg.get("backend", {})
        det_cfg = cfg.get("object_detector", {})
        servo_cfg = cfg.get("visual_servo", {})

        limits = SafetyLimits(
            max_vx=float(safety_cfg.get("max_vx", 0.8)),
            max_vy=float(safety_cfg.get("max_vy", 0.8)),
            max_vz=float(safety_cfg.get("max_vz", 0.5)),
            max_yaw_rate=float(safety_cfg.get("max_yaw_rate", 45.0)),
            low_battery_pct=float(safety_cfg.get("low_battery_pct", 15.0)),
            takeoff_altitude_m=float(backend_cfg.get("takeoff_altitude_m", 1.2)),
        )
        self.state_machine = FlightStateMachine(limits=limits)
        self.arbiter = CommandArbiter(
            self.state_machine,
            operator_lockout_ms=int(safety_cfg.get("operator_lockout_ms", 1500)),
        )
        self.visual_servo = VisualServoController(
            VisualServoSettings(
                target_classes=tuple(det_cfg.get("target_classes", ["person"])),
                target_height_ratio=float(servo_cfg.get("target_height_ratio", 0.48)),
                deadband=float(servo_cfg.get("deadband", 0.08)),
                kp_yaw=float(servo_cfg.get("kp_yaw", 40.0)),
                ki_yaw=float(servo_cfg.get("ki_yaw", 0.0)),
                kd_yaw=float(servo_cfg.get("kd_yaw", 6.0)),
                kp_vz=float(servo_cfg.get("kp_vz", 0.65)),
                ki_vz=float(servo_cfg.get("ki_vz", 0.0)),
                kd_vz=float(servo_cfg.get("kd_vz", 0.1)),
                kp_vx=float(servo_cfg.get("kp_vx", 1.1)),
                ki_vx=float(servo_cfg.get("ki_vx", 0.0)),
                kd_vx=float(servo_cfg.get("kd_vx", 0.15)),
                coast_ms=int(servo_cfg.get("coast_ms", 500)),
                lost_hover_ms=int(servo_cfg.get("lost_hover_ms", 3000)),
            )
        )

        self.object_detector = ObjectDetector(
            engine=str(det_cfg.get("engine", "auto")),
            model_path=str(det_cfg.get("model_path", "yolov8n.pt")),
            target_classes=list(det_cfg.get("target_classes", ["person"])),
            min_confidence=float(det_cfg.get("min_confidence", 0.45)),
            iou_match_threshold=float(det_cfg.get("iou_match_threshold", 0.35)),
        )
        self.gesture_detector = GestureDetector(cfg.get("gesture", {}))
        self.voice_listener = VoiceListener(cfg.get("voice", {}), safety_cfg=safety_cfg)
        self.backend: DroneBackend = create_backend(backend_cfg)
        self.hud = HudRenderer()
        self.camera = None

    def _apply_decision(self, decision: StateDecision) -> None:
        if not decision.accepted:
            return
        if decision.backend_call == "takeoff":
            self.backend.takeoff(self.state_machine.limits.takeoff_altitude_m)
        elif decision.backend_call == "land":
            self.backend.land()
        elif decision.backend_call == "hover":
            self.backend.hover()
        elif decision.backend_call == "estop":
            self.backend.emergency_stop()
        elif decision.backend_call == "velocity":
            self.backend.set_velocity(decision.vx, decision.vy, decision.vz, decision.yaw_rate)

    def _handle_key(self, key: int) -> bool:
        """Process OpenCV keyboard shortcuts. Return False to quit."""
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
                self.arbiter.submit(
                    DroneCommand(CommandAction.FOLLOW_START, CommandSource.OVERRIDE, params={"target_class": "person"})
                )
        elif key in (ord("w"), ord("W")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": 0.5}, ttl_ms=400))
        elif key in (ord("s"), ord("S")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": -0.5}, ttl_ms=400))
        elif key in (ord("a"), ord("A")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vy": -0.5}, ttl_ms=400))
        elif key in (ord("d"), ord("D")):
            self.arbiter.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vy": 0.5}, ttl_ms=400))
        return True

    def run(self, headless: bool = False, max_frames: int | None = None) -> None:
        self.camera = create_camera(self.cfg.get("camera", {}))
        self.backend.connect()
        self.voice_listener.start()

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

        print(
            f"[DroneApp] Engines -> detector={self.object_detector.active_engine}, "
            f"gesture={self.gesture_detector.active_engine}, "
            f"voice={self.voice_listener.active_engine}, "
            f"backend={self.cfg.get('backend', {}).get('type', 'sim_webcam')}"
        )
        if not headless:
            print("[DroneApp] Tip: Type voice phrases in this terminal (e.g. 'aero takeoff', 'aero follow me', 'aero land').")

        prev_t = time.monotonic()
        frames = 0
        window_name = str(self.cfg.get("hud", {}).get("window_name", "Multimodal Drone Control"))
        deadband = float(self.cfg.get("visual_servo", {}).get("deadband", 0.08))

        try:
            while max_frames is None or frames < max_frames:
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                now_t = time.monotonic()
                dt = max(0.001, now_t - prev_t)
                prev_t = now_t
                cur_ms = now_ms()

                while not text_queue.empty():
                    phrase = text_queue.get_nowait()
                    if phrase:
                        self.voice_listener.submit_text(phrase)

                for voice_cmd in self.voice_listener.poll():
                    self.arbiter.submit(voice_cmd)

                follow_active = self.state_machine.state == FlightState.FOLLOW_TARGET
                sign_cmd, gesture_event, hands = self.gesture_detector.process(
                    frame,
                    follow_active=follow_active,
                    current_ms=cur_ms,
                )
                if sign_cmd is not None:
                    self.arbiter.submit(sign_cmd)

                detections = self.object_detector.detect(frame)
                locked_target = None
                if follow_active:
                    cv_cmd, locked_target = self.visual_servo.compute(
                        detections,
                        frame_width=frame.shape[1],
                        frame_height=frame.shape[0],
                        current_ms=cur_ms,
                    )
                    if cv_cmd is not None:
                        self.arbiter.submit(cv_cmd)
                else:
                    self.visual_servo.reset()

                self.backend.step(dt)
                telemetry = self.backend.get_telemetry()
                decisions = self.arbiter.step(
                    battery_pct=telemetry.battery_pct,
                    altitude_m=telemetry.z,
                    current_ms=cur_ms,
                )
                for dec in decisions:
                    self._apply_decision(dec)

                telemetry = self.backend.get_telemetry()
                telemetry.state = self.state_machine.state
                telemetry.target_locked_id = self.state_machine.target_locked_id
                telemetry.last_action = self.state_machine.last_action_label
                if self.voice_listener.last_transcript:
                    telemetry.last_voice = self.voice_listener.last_transcript
                if gesture_event is not None:
                    telemetry.last_sign = gesture_event.sign

                if not headless:
                    rendered = self.hud.render(
                        frame=frame,
                        telemetry=telemetry,
                        detections=detections,
                        locked_target=locked_target,
                        hands=hands,
                        gesture_event=gesture_event,
                        engines={
                            "detector": self.object_detector.active_engine,
                            "gesture": self.gesture_detector.active_engine,
                            "voice": self.voice_listener.active_engine,
                        },
                        deadband=deadband,
                    )
                    cv2.imshow(window_name, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and not self._handle_key(key):
                        break

                frames += 1
        finally:
            stop_stdin.set()
            self.voice_listener.stop()
            self.gesture_detector.close()
            if self.camera is not None:
                self.camera.close()
            self.backend.disconnect()
            if not headless:
                cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal CV + Voice + Sign Drone Controller")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--frames", type=int, default=None, help="Stop after N frames (useful for tests)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    app = DroneApp(cfg)
    app.run(headless=args.headless, max_frames=args.frames)


if __name__ == "__main__":
    main()
