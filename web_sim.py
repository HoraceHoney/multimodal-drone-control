"""Live browser-visible Drone + Person + Random Obstacles simulator (powered by Eclipse SUMO / SimWorld)."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np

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
from core.obstacle_avoidance import ObstacleAvoider, ObstacleCircle
from core.state_machine import FlightStateMachine, SafetyLimits, StateDecision
from core.tail_controller import TailController, TailSettings, TailState
from core.visual_servo import VisualServoController, VisualServoSettings
from main import load_config
from perception.gesture_detector import GestureClassifier, HandObservation
from perception.object_detector import ObjectDetector, SimpleIoUTracker
from perception.voice_listener import VoiceIntentParser
from sim_world.world import SimWorld, detect_person_from_fpv
from sumo_sim.scenario_gen import find_sumo_binary, generate_sumo_scenario


def _extract_road_polylines(net_xml_path: str) -> tuple[list[list[tuple[float, float]]], tuple[float, float, float, float]]:
    tree = ET.parse(net_xml_path)
    root = tree.getroot()
    roads: list[list[tuple[float, float]]] = []
    min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9
    for edge in root.findall("edge"):
        if edge.get("id", "").startswith(":"):
            continue
        for lane in edge.findall("lane"):
            shape = lane.get("shape", "")
            pts: list[tuple[float, float]] = []
            for tok in shape.split():
                xs, ys = tok.split(",")
                x, y = float(xs), float(ys)
                pts.append((x, y))
                min_x, min_y = min(min_x, x), min(min_y, y)
                max_x, max_y = max(max_x, x), max(max_y, y)
            if len(pts) >= 2:
                roads.append(pts)
    return roads, (min_x, min_y, max_x, max_y)


def _hand_preset(sign_name: str) -> list[HandObservation]:
    import random
    from ml.collect_sign_data import synthesize_hand_landmarks

    target = "OPEN_PALM" if sign_name == "TWO_PALMS" else sign_name
    pts = synthesize_hand_landmarks(
        target,
        random.Random(42),
        np.random.default_rng(42),
        noise_std=0.0,
        canonical=True,
    )
    obs = HandObservation(landmarks=pts, handedness="Right", confidence=0.98)
    return [obs, obs] if sign_name == "TWO_PALMS" else [obs]


class WebSimEngine:
    """Thread-safe simulation loop exposing state + FPV JPEG to the web server."""

    def __init__(self, cfg: dict[str, Any], use_sumo: bool = True, num_obstacles: int = 16, seed: int = 42) -> None:
        self.cfg = cfg
        self.use_sumo = use_sumo
        self.num_obstacles = num_obstacles
        self.seed = seed

        safety_cfg = cfg.get("safety", {})
        servo_cfg = cfg.get("visual_servo", {})
        tail_cfg = cfg.get("tailing", {})
        limits = SafetyLimits(
            max_vx=float(tail_cfg.get("max_tail_speed", 2.6)),
            max_vy=float(tail_cfg.get("max_tail_speed", 2.6)),
            max_vz=float(safety_cfg.get("max_vz", 0.8)),
            max_yaw_rate=float(safety_cfg.get("max_yaw_rate", 60.0)),
            low_battery_pct=float(safety_cfg.get("low_battery_pct", 15.0)),
            takeoff_altitude_m=float(tail_cfg.get("cruise_altitude_m", 2.5)),
        )
        self.state_machine = FlightStateMachine(limits=limits)
        self.arbiter = CommandArbiter(self.state_machine, operator_lockout_ms=1500)
        self.camera_pitch_deg = float(tail_cfg.get("camera_pitch_deg", 16.0))
        self.tail_controller = TailController(
            TailSettings(
                standoff_distance_m=float(tail_cfg.get("standoff_distance_m", 4.5)),
                listen_standoff_m=float(tail_cfg.get("listen_standoff_m", 2.0)),
                cruise_altitude_m=float(tail_cfg.get("cruise_altitude_m", 2.5)),
                listen_altitude_m=float(tail_cfg.get("listen_altitude_m", 1.6)),
                max_tail_speed=float(tail_cfg.get("max_tail_speed", 2.6)),
                corner_pursuit_timeout_ms=int(tail_cfg.get("corner_pursuit_timeout_ms", 6000)),
                min_reid_similarity=float(tail_cfg.get("min_reid_similarity", 0.58)),
            )
        )
        self.visual_servo = VisualServoController(
            VisualServoSettings(
                target_classes=("person",),
                target_height_ratio=float(servo_cfg.get("target_height_ratio", 0.36)),
                deadband=float(servo_cfg.get("deadband", 0.06)),
                kp_yaw=float(servo_cfg.get("kp_yaw", 45.0)),
                kd_yaw=float(servo_cfg.get("kd_yaw", 6.0)),
                kp_vz=float(servo_cfg.get("kp_vz", 0.65)),
                kp_vx=float(servo_cfg.get("kp_vx", 1.7)),
                coast_ms=500,
                lost_hover_ms=4000,
            )
        )
        self.avoider = ObstacleAvoider(drone_radius=0.5, influence_dist=2.4, max_speed=limits.max_vx)
        self.voice_parser = VoiceIntentParser(
            wake_word="aero",
            require_wake_word=True,
            nudge_speed=1.0,
            ml_model_path=cfg.get("voice", {}).get("ml_model_path", "models/voice_intent_mlp.pt"),
        )
        self.gesture_classifier = GestureClassifier(
            hold_ms=0,
            estop_hold_ms=0,
            cooldown_ms=250,
            nudge_speed=1.0,
            ml_model_path=cfg.get("gesture", {}).get("ml_model_path", "models/sign_mlp.pt"),
        )
        self._last_tail_out: Any = None
        self.backend = SimWebcamBackend()
        self.backend.connect()

        self.roads: list[list[tuple[float, float]]] = []
        self.bounds: tuple[float, float, float, float] = (-7.0, -7.0, 7.0, 7.0)
        self.vehicles: list[dict[str, Any]] = []
        self.obstacles: list[ObstacleCircle] = []
        self.fpv_world = SimWorld(arena_half_size=80.0, num_obstacles=0, seed=seed)
        self.fpv_tracker = SimpleIoUTracker(iou_threshold=0.2, max_missed=10)
        self._traci: Any = None
        self._sumo_active = False
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        self.last_voice = ""
        self.last_sign = ""
        self.latest_snapshot: dict[str, Any] = {}
        self.latest_fpv_b64: str = ""
        self._trail: list[tuple[float, float]] = []
        self._collisions = 0
        self._in_collision = False
        self._person_paused = False
        self._last_person_xy = (52.0, 52.0)
        self._aimed_at_person = False
        self.extra_pedestrians: list[tuple[float, float, float]] = []
        self.wind_enabled: bool = True
        self._wind_xy: tuple[float, float] = (0.0, 0.0)
        self.weather: str = "day"
        self.nav_policy: Any = None
        self.use_neural_nav = False

        nav_ckpt = Path("models/nav_policy.pt")
        if nav_ckpt.exists():
            try:
                from ml.nav_policy import TorchNavPolicyPredictor

                self.nav_policy = TorchNavPolicyPredictor(nav_ckpt)
                self.use_neural_nav = True
            except Exception:
                self.nav_policy = None
                self.use_neural_nav = False

        self.yolo_detector: ObjectDetector | None = None
        self.use_yolo_cv = False
        yolo_ckpt = Path("models/drone_yolov8n.pt")
        if yolo_ckpt.exists():
            try:
                self.yolo_detector = ObjectDetector(
                    engine="yolo",
                    model_path=str(yolo_ckpt),
                    target_classes=["person", "obstacle"],
                    min_confidence=0.35,
                )
                self.use_yolo_cv = True
            except Exception:
                self.yolo_detector = None
                self.use_yolo_cv = False

        self._init_world(seed=seed)

    def _init_world(self, seed: int) -> None:
        if self.use_sumo:
            try:
                import traci  # type: ignore

                cfg_path, obs, spawn = generate_sumo_scenario(num_obstacles=self.num_obstacles, seed=seed)
                net_path = cfg_path.parent / "city.net.xml"
                self.roads, self.bounds = _extract_road_polylines(str(net_path))
                self.obstacles = obs
                self.fpv_world.obstacles = list(obs)
                self.backend.get_telemetry().x = spawn[0]
                self.backend.get_telemetry().y = spawn[1]

                if self._sumo_active and self._traci is not None:
                    try:
                        self._traci.close()
                    except Exception:
                        pass
                sumo_bin = find_sumo_binary(gui=False)
                traci.start([sumo_bin, "-c", str(cfg_path)])
                self._traci = traci
                self._sumo_active = True
                return
            except Exception:
                self._sumo_active = False

        # Fallback to standalone SimWorld
        self.fpv_world = SimWorld(arena_half_size=6.5, num_obstacles=self.num_obstacles, seed=seed)
        self.obstacles = list(self.fpv_world.obstacles)
        self.bounds = (-6.5, -6.5, 6.5, 6.5)
        self.roads = []
        self.backend.get_telemetry().x = 0.0
        self.backend.get_telemetry().y = 0.0

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sumo_active and self._traci is not None:
            try:
                self._traci.close()
            except Exception:
                pass
        self.backend.disconnect()

    def handle_ui_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        kind = str(payload.get("type", ""))
        cur_ms = now_ms()
        with self._lock:
            if kind == "action":
                act = str(payload.get("action", "")).upper()
                if act == "RESET":
                    self.state_machine.reset_from_estop()
                    return {"ok": True, "msg": "Reset from E-STOP"}
                if act == "RANDOM_OBSTACLES":
                    self.seed += 1
                    self._trail.clear()
                    self._collisions = 0
                    self._init_world(seed=self.seed)
                    return {"ok": True, "msg": f"Generated {len(self.obstacles)} random obstacles (seed={self.seed})"}
                if act == "TOGGLE_PERSON":
                    self._person_paused = not self._person_paused
                    self.fpv_world.person.paused = self._person_paused
                    return {"ok": True, "msg": f"Person {'paused' if self._person_paused else 'walking'}"}
                if act == "TOGGLE_NAV_MODE":
                    if self.nav_policy is None:
                        return {"ok": False, "msg": "models/nav_policy.pt not loaded"}
                    self.use_neural_nav = not self.use_neural_nav
                    mode_lbl = "PyTorch NavPolicyMLP" if self.use_neural_nav else "PID + LiDAR"
                    return {"ok": True, "msg": f"Nav Mode -> {mode_lbl}"}
                if act == "TOGGLE_CV_MODE":
                    if self.yolo_detector is None:
                        return {"ok": False, "msg": "models/drone_yolov8n.pt not loaded"}
                    self.use_yolo_cv = not self.use_yolo_cv
                    cv_lbl = "YOLOv8n (Person+Obstacle)" if self.use_yolo_cv else "OpenCV HSV"
                    return {"ok": True, "msg": f"CV Mode -> {cv_lbl}"}
                if act == "TOGGLE_WIND":
                    self.wind_enabled = not self.wind_enabled
                    return {"ok": True, "msg": f"Wind {'ON' if self.wind_enabled else 'OFF'}"}
                if act == "CYCLE_WEATHER":
                    order = ("day", "dusk", "fog")
                    self.weather = order[(order.index(self.weather) + 1) % len(order)]
                    return {"ok": True, "msg": f"Weather -> {self.weather.upper()}"}
                if act == "TAIL_CLOSER":
                    d = self.tail_controller.adjust_standoff(-1.0)
                    return {"ok": True, "msg": f"Stand-off -> {d:.1f}m"}
                if act == "TAIL_FARTHER":
                    d = self.tail_controller.adjust_standoff(1.0)
                    return {"ok": True, "msg": f"Stand-off -> {d:.1f}m"}
                if act == "FOLLOW_TOGGLE":
                    action = (
                        CommandAction.FOLLOW_STOP
                        if self.state_machine.state == FlightState.FOLLOW_TARGET
                        else CommandAction.FOLLOW_START
                    )
                    self.arbiter.submit(DroneCommand(action, CommandSource.UI, params={"target_class": "person"}, timestamp_ms=cur_ms))
                    return {"ok": True, "msg": action.value}
                if act in CommandAction.__members__:
                    self.arbiter.submit(DroneCommand(CommandAction[act], CommandSource.UI, timestamp_ms=cur_ms))
                    return {"ok": True, "msg": act}

            elif kind == "velocity":
                vx = float(payload.get("vx", 0.0))
                vy = float(payload.get("vy", 0.0))
                vz = float(payload.get("vz", 0.0))
                yaw_rate = float(payload.get("yaw_rate", 0.0))
                self.arbiter.submit(
                    DroneCommand(
                        CommandAction.VELOCITY,
                        CommandSource.UI,
                        params={"vx": vx, "vy": vy, "vz": vz, "yaw_rate": yaw_rate},
                        ttl_ms=500,
                        timestamp_ms=cur_ms,
                    )
                )
                return {"ok": True, "msg": "velocity"}

            elif kind == "voice":
                text = str(payload.get("text", "")).strip()
                self.last_voice = text
                bypass = bool(payload.get("direct", False)) or self.state_machine.instructor_listening
                cmd = self.voice_parser.parse(text, bypass_wake_word=bypass, current_ms=cur_ms)
                if cmd is not None:
                    self.arbiter.submit(cmd)
                    return {"ok": True, "msg": f"Voice -> {cmd.action.value}"}
                return {"ok": False, "msg": f"Ignored '{text}' (say 'aero ...' or use Thumbs Up to listen)"}

            elif kind == "sign":
                sign_name = str(payload.get("sign", "")).upper()
                self.gesture_classifier.set_flight_status(
                    airborne=self.backend.get_telemetry().armed,
                    follow_active=(self.state_machine.state == FlightState.FOLLOW_TARGET),
                )
                cmd, ev = self.gesture_classifier.update(_hand_preset(sign_name), current_ms=cur_ms)
                if ev is not None:
                    self.last_sign = ev.sign
                if cmd is not None:
                    self.arbiter.submit(cmd)
                    return {"ok": True, "msg": f"Sign {sign_name} -> {cmd.action.value}"}
                return {"ok": False, "msg": f"Sign {sign_name} in cooldown"}

        return {"ok": False, "msg": "Unknown command"}

    def _all_obstacles(self) -> list[ObstacleCircle]:
        """Combine static buildings/trees/crates with dynamic moving SUMO vehicles."""
        dyn = [
            ObstacleCircle(
                obs_id=1000 + i,
                x=float(v["x"]),
                y=float(v["y"]),
                radius=1.3 if "truck" in str(v.get("type", "")) else 1.0,
                height=2.4 if "truck" in str(v.get("type", "")) else 1.6,
                kind="vehicle",
            )
            for i, v in enumerate(self.vehicles)
        ]
        return list(self.obstacles) + dyn

    def _apply_decision(self, dec: StateDecision) -> None:
        if not dec.accepted:
            return
        tel = self.backend.get_telemetry()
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
                self._all_obstacles(),
            )
            self.backend.set_velocity(avoid.vx, avoid.vy, avoid.vz, avoid.yaw_rate)

    def _loop(self) -> None:
        dt = 0.05
        step_idx = 0
        while self._running:
            t_start = time.monotonic()
            with self._lock:
                cur_ms = now_ms()
                if self._sumo_active and self._traci is not None:
                    if not self._person_paused:
                        self._traci.simulationStep()
                    persons = self._traci.person.getIDList()
                    extra_peds: list[tuple[float, float, float]] = []
                    for pid in persons:
                        px, py = self._traci.person.getPosition(pid)
                        if pid == "target_person":
                            self._last_person_xy = (float(px), float(py))
                            self.fpv_world.person.x, self.fpv_world.person.y = self._last_person_xy
                            self.fpv_world.person.walk_phase += dt * 7.5
                            if not self._aimed_at_person:
                                tel_aim = self.backend.get_telemetry()
                                tel_aim.yaw_deg = math.degrees(math.atan2(py - tel_aim.y, px - tel_aim.x)) % 360.0
                                self._aimed_at_person = True
                        else:
                            extra_peds.append((float(px), float(py), step_idx * 0.35 + len(extra_peds)))
                    self.extra_pedestrians = extra_peds
                    vehs = []
                    for vid in self._traci.vehicle.getIDList():
                        vx_p, vy_p = self._traci.vehicle.getPosition(vid)
                        vtype = str(self._traci.vehicle.getTypeID(vid))
                        vehs.append({"id": vid, "type": vtype, "x": float(vx_p), "y": float(vy_p)})
                    self.vehicles = vehs
                else:
                    tel_pre = self.backend.get_telemetry()
                    self.fpv_world.step(dt, tel_pre.x, tel_pre.y, tel_pre.z, tel_pre.armed)

                tel = self.backend.get_telemetry()
                if step_idx == 1 and not self._sumo_active:
                    dx_p = self.fpv_world.person.x - tel.x
                    dy_p = self.fpv_world.person.y - tel.y
                    tel.yaw_deg = math.degrees(math.atan2(dy_p, dx_p)) % 360.0

                fpv = self.fpv_world.render_drone_fpv(
                    tel.x,
                    tel.y,
                    max(tel.z, 0.4),
                    tel.yaw_deg,
                    560,
                    400,
                    extra_pedestrians=self.extra_pedestrians,
                    extra_vehicles=self.vehicles,
                    roads=self.roads,
                    weather=self.weather,
                    camera_pitch_deg=self.camera_pitch_deg,
                )
                if self.use_yolo_cv and self.yolo_detector is not None:
                    detections = self.yolo_detector.detect(fpv)
                else:
                    detections = detect_person_from_fpv(fpv, self.fpv_tracker)

                locked = None
                all_obs = self._all_obstacles()
                tail_out = None
                if self.state_machine.state == FlightState.FOLLOW_TARGET:
                    self.tail_controller.set_profile(self.state_machine.tail_profile)
                    tail_out = self.tail_controller.step(
                        frame=fpv,
                        detections=detections,
                        drone_x=tel.x,
                        drone_y=tel.y,
                        drone_z=tel.z,
                        drone_yaw_deg=tel.yaw_deg,
                        current_ms=cur_ms,
                    )
                    locked = tail_out.locked_target
                    cv_cmd = tail_out.command

                    if (
                        self.use_neural_nav
                        and self.nav_policy is not None
                        and tail_out.tail_state == TailState.LOCKED
                        and locked is not None
                    ):
                        rays = self.avoider.compute_rays(tel.x, tel.y, tel.z, tel.yaw_deg, all_obs)
                        ray_norm = [min(d / self.avoider.max_ray_range, 1.0) for _, d in rays]
                        cx_t, cy_t = locked.center
                        err_x = (cx_t - 280.0) / 280.0
                        err_y = (200.0 - cy_t) / 200.0
                        err_d = (tail_out.est_distance_m - tail_out.desired_standoff_m) / max(tail_out.desired_standoff_m, 1.0)
                        obs_vec = np.array([err_x, err_y, max(-0.5, min(0.5, err_d)), 1.0, *ray_norm], dtype=np.float32)
                        nvx, nvy, _, nyaw = self.nav_policy.predict(obs_vec)
                        nvz = max(-0.8, min(0.8, (tail_out.desired_altitude_m - tel.z) * 0.9))
                        cv_cmd = DroneCommand(
                            action=CommandAction.VELOCITY,
                            source=CommandSource.CV_TRACKER,
                            priority=Priority.CV_TRACKER,
                            params={"vx": nvx, "vy": nvy, "vz": nvz, "yaw_rate": nyaw, "track_id": locked.track_id},
                            ttl_ms=350,
                            timestamp_ms=cur_ms,
                        )
                    if cv_cmd is not None:
                        self.arbiter.submit(cv_cmd)
                else:
                    self.tail_controller.reset()
                self._last_tail_out = tail_out

                self.backend.step(dt)
                tel = self.backend.get_telemetry()
                # Wind gust disturbance while airborne
                if self.wind_enabled and tel.armed and self.state_machine.state != FlightState.LANDING:
                    t_s = step_idx * dt
                    wx = 0.14 * math.sin(t_s * 0.45) + 0.06 * math.cos(t_s * 1.3)
                    wy = 0.11 * math.cos(t_s * 0.38)
                    self._wind_xy = (wx, wy)
                    tel.x += wx * dt
                    tel.y += wy * dt
                else:
                    self._wind_xy = (0.0, 0.0)

                decisions = self.arbiter.step(tel.battery_pct, tel.z, current_ms=cur_ms)
                for dec in decisions:
                    self._apply_decision(dec)

                tel = self.backend.get_telemetry()
                avoid = self.avoider.filter_velocity(
                    tel.vx, tel.vy, tel.vz, tel.yaw_rate,
                    tel.x, tel.y, tel.z, tel.yaw_deg,
                    all_obs,
                )
                if tel.armed and self.state_machine.state in {FlightState.FOLLOW_TARGET, FlightState.MANUAL_MOVE}:
                    if avoid.avoidance_active:
                        self.backend.set_velocity(avoid.vx, avoid.vy, avoid.vz, avoid.yaw_rate)

                # Collision check & trail
                colliding = False
                if tel.armed:
                    if not self._trail or math.hypot(tel.x - self._trail[-1][0], tel.y - self._trail[-1][1]) > 0.25:
                        self._trail.append((tel.x, tel.y))
                        if len(self._trail) > 300:
                            self._trail.pop(0)
                    for obs in all_obs:
                        if tel.z <= obs.height + 0.15 and math.hypot(tel.x - obs.x, tel.y - obs.y) < (obs.radius + 0.35):
                            colliding = True
                            break
                if colliding and not self._in_collision:
                    self._collisions += 1
                self._in_collision = colliding

                # Draw CV overlays onto FPV preview
                for det in detections:
                    x1, y1, x2, y2 = det.bbox
                    is_locked = locked is not None and det.track_id == locked.track_id
                    if det.label == "obstacle":
                        col = (60, 90, 255)
                    else:
                        col = (40, 240, 120) if is_locked else (255, 190, 60)
                    cv2.rectangle(fpv, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(fpv, f"{'[LOCK] ' if is_locked else ''}{det.label}#{det.track_id} {det.confidence:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)
                if avoid.avoidance_active:
                    cv2.rectangle(fpv, (270, 366), (550, 394), (25, 45, 170), -1)
                    cv2.putText(fpv, f"AVOIDING OBSTACLE ({avoid.min_clearance_m:.2f}m)", (278, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 235, 255), 1)
                _, jpg = cv2.imencode(".jpg", fpv, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                self.latest_fpv_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

                self.latest_snapshot = {
                    "engine": "Eclipse SUMO (TraCI)" if self._sumo_active else "SimWorld",
                    "state": self.state_machine.state.value,
                    "armed": tel.armed,
                    "drone": {"x": tel.x, "y": tel.y, "z": tel.z, "yaw_deg": tel.yaw_deg, "vx": tel.vx, "vy": tel.vy, "vz": tel.vz, "yaw_rate": tel.yaw_rate, "battery": tel.battery_pct},
                    "person": {"x": self.fpv_world.person.x, "y": self.fpv_world.person.y, "paused": self._person_paused},
                    "extra_peds": [{"x": ep[0], "y": ep[1]} for ep in self.extra_pedestrians],
                    "vehicles": self.vehicles,
                    "wind": {"enabled": self.wind_enabled, "wx": self._wind_xy[0], "wy": self._wind_xy[1]},
                    "weather": self.weather,
                    "obstacles": [{"id": o.obs_id, "x": o.x, "y": o.y, "r": o.radius, "h": o.height, "kind": o.kind} for o in self.obstacles],
                    "roads": self.roads,
                    "bounds": self.bounds,
                    "trail": self._trail,
                    "rays": [{"a": a, "d": d} for a, d in avoid.ray_distances],
                    "avoidance_active": avoid.avoidance_active,
                    "min_clearance": avoid.min_clearance_m,
                    "collisions": self._collisions,
                    "last_voice": self.last_voice,
                    "last_sign": self.last_sign,
                    "last_action": self.state_machine.last_action_label,
                    "nav_mode": "PyTorch NavPolicyMLP" if (self.use_neural_nav and self.nav_policy is not None) else "TailController",
                    "cv_mode": "YOLOv8n (Person+Obstacle)" if (self.use_yolo_cv and self.yolo_detector is not None) else "OpenCV HSV",
                    "tail": {
                        "state": tail_out.tail_state.value if tail_out else "IDLE",
                        "profile": self.state_machine.tail_profile,
                        "listening": self.state_machine.instructor_listening,
                        "est_dist": tail_out.est_distance_m if tail_out else 0.0,
                        "target_dist": self.tail_controller.desired_standoff_m,
                        "breadcrumbs": tail_out.breadcrumbs if tail_out else [],
                    },
                    "fpv_jpg": self.latest_fpv_b64,
                }
                step_idx += 1

            elapsed = time.monotonic() - t_start
            if elapsed < dt:
                time.sleep(dt - elapsed)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SUMO + CV + Voice + Sign Drone Simulator</title>
<style>
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:#0e1218; color:#e6edf3; }
  header { padding:10px 18px; background:#161c24; border-bottom:1px solid #2a3442; display:flex; justify-content:space-between; align-items:center; }
  .badge { padding:4px 10px; border-radius:999px; font-weight:700; font-size:13px; background:#1f2a38; color:#7dd3fc; }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap:12px; padding:12px; }
  .card { background:#151b23; border:1px solid #283240; border-radius:10px; padding:10px; }
  .card h3 { margin:0 0 8px 0; font-size:14px; color:#93c5fd; letter-spacing:0.3px; }
  #fpvImg { width:100%; height:390px; object-fit:contain; background:#090c10; border-radius:6px; }
  #arenaCanvas { width:100%; height:390px; background:#0d131a; border-radius:6px; display:block; }
  .controls { display:grid; grid-template-columns: 1.2fr 1fr 1fr; gap:12px; padding:0 12px 12px 12px; }
  .btn-row { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }
  button { background:#233042; color:#e6edf3; border:1px solid #35475e; border-radius:6px; padding:6px 10px; cursor:pointer; font-size:12px; font-weight:600; }
  button:hover { background:#2e4058; }
  button.primary { background:#1d4ed8; border-color:#3b82f6; }
  button.good { background:#15803d; border-color:#22c55e; }
  button.danger { background:#b91c1c; border-color:#ef4444; }
  input { background:#0d1218; color:#e6edf3; border:1px solid #334155; border-radius:6px; padding:6px 10px; width:62%; font-size:13px; }
  .meta { font-size:12px; color:#94a3b8; line-height:1.6; }
  .val { color:#f8fafc; font-weight:600; }
</style>
</head>
<body>
<header>
  <div><strong>Multimodal Drone Simulator</strong> &nbsp;<span id="engineBadge" class="badge">Loading...</span> &nbsp;<span id="cvBadge" class="badge">CV</span> &nbsp;<span id="navBadge" class="badge">Tail</span> &nbsp;<span id="tailBadge" class="badge">IDLE</span> &nbsp;<span id="weatherBadge" class="badge">DAY</span></div>
  <div>State: <span id="stateBadge" class="badge">DISARMED</span> &nbsp; Alt: <span id="altVal" class="val">0.0m</span> &nbsp; Dist: <span id="distVal" class="val">-</span> &nbsp; Clr: <span id="clrVal" class="val">-</span></div>
</header>

<div class="grid">
  <div class="card">
    <h3>DRONE ONBOARD FPV CAMERA (LIVE CV PERSON DETECTION)</h3>
    <img id="fpvImg" alt="Drone FPV"/>
  </div>
  <div class="card">
    <h3>SUMO CITY ARENA + DRONE + WALKING PERSON + RANDOM OBSTACLES</h3>
    <canvas id="arenaCanvas" width="600" height="390"></canvas>
  </div>
</div>

<div class="controls">
  <div class="card">
    <h3>FLIGHT & ARENA CONTROLS</h3>
    <div class="btn-row">
      <button class="good" onclick="sendAction('TAKEOFF')">Takeoff (O)</button>
      <button class="primary" onclick="sendAction('FOLLOW_TOGGLE')">Follow Person (F)</button>
      <button onclick="sendAction('HOVER')">Hover (H)</button>
      <button onclick="sendAction('LAND')">Land (L)</button>
      <button class="danger" onclick="sendAction('ESTOP')">E-STOP (X)</button>
      <button onclick="sendAction('RESET')">Reset (R)</button>
    </div>
    <div class="btn-row">
      <button onclick="sendVel(1.2,0,0,0)">Forward (W)</button>
      <button onclick="sendVel(-1.2,0,0,0)">Back (S)</button>
      <button onclick="sendVel(0,-1.2,0,0)">Left (A)</button>
      <button onclick="sendVel(0,1.2,0,0)">Right (D)</button>
      <button onclick="sendAction('RANDOM_OBSTACLES')">New Random Obstacles (N)</button>
      <button onclick="sendAction('TOGGLE_PERSON')">Pause/Resume Person (P)</button>
      <button class="primary" onclick="sendAction('TOGGLE_NAV_MODE')">Switch PID / Neural Nav (M)</button>
      <button class="primary" onclick="sendAction('TOGGLE_CV_MODE')">Switch HSV / YOLOv8n (C)</button>
      <button onclick="sendAction('TOGGLE_WIND')">Wind Gusts (G)</button>
      <button onclick="sendAction('CYCLE_WEATHER')">Weather: Day/Dusk/Fog (V)</button>
    </div>
    <div class="meta">Pos: <span id="posVal" class="val">-</span> | Traffic: <span id="trafVal" class="val">0</span> | Wind: <span id="windVal" class="val">0.0m/s</span> | Collisions: <span id="colVal" class="val">0</span> | Act: <span id="actVal" class="val">-</span></div>
  </div>

  <div class="card">
    <h3>VOICE COMMANDS (WAKE WORD: "aero")</h3>
    <div class="btn-row">
      <input id="voiceInput" placeholder="e.g. aero takeoff, aero follow me, aero land" onkeydown="if(event.key==='Enter')sendVoice()"/>
      <button class="primary" onclick="sendVoice()">Send</button>
      <button onclick="startSpeech()">Mic</button>
    </div>
    <div class="btn-row">
      <button onclick="quickVoice('aero takeoff')">"aero takeoff"</button>
      <button onclick="quickVoice('aero follow me')">"aero follow me"</button>
      <button onclick="quickVoice('aero come close')">"aero come close"</button>
      <button onclick="quickVoice('aero stay in range')">"aero stay in range"</button>
      <button onclick="quickVoice('aero land')">"aero land"</button>
    </div>
    <div class="meta">Last Voice: <span id="voiceVal" class="val">-</span> | Listen Mode: <span id="listenVal" class="val">WAKE-WORD</span></div>
  </div>

  <div class="card">
    <h3>INSTRUCTOR HAND SIGN COMMANDS</h3>
    <div class="btn-row">
      <button onclick="sendSign('THUMBS_UP')">Thumbs Up (Takeoff / Close &amp; Listen)</button>
      <button class="good" onclick="sendSign('THREE_FINGERS')">3 Fingers (Monitor Range)</button>
      <button onclick="sendSign('PEACE')">Peace (Toggle Follow)</button>
      <button onclick="sendSign('OPEN_PALM')">Open Palm (Hover)</button>
      <button onclick="sendSign('FIST')">Fist (Land)</button>
      <button onclick="sendSign('POINT_LEFT')">Point Left</button>
      <button onclick="sendSign('POINT_RIGHT')">Point Right</button>
      <button class="danger" onclick="sendSign('TWO_PALMS')">Two Palms (E-STOP)</button>
    </div>
    <div class="meta">Last Sign: <span id="signVal" class="val">-</span> | Feedback: <span id="statusMsg" class="val">Ready</span></div>
  </div>
</div>

<script>
const canvas = document.getElementById('arenaCanvas');
const ctx = canvas.getContext('2d');

async function postCmd(body) {
  const res = await fetch('/api/command', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
  const data = await res.json();
  document.getElementById('statusMsg').textContent = data.msg || '';
}
function sendAction(action) { postCmd({ type:'action', action }); }
function sendVel(vx,vy,vz,yaw_rate) { postCmd({ type:'velocity', vx, vy, vz, yaw_rate }); }
function sendSign(sign) { postCmd({ type:'sign', sign }); }
function sendVoice() {
  const inp = document.getElementById('voiceInput');
  if (inp.value.trim()) { postCmd({ type:'voice', text: inp.value.trim() }); inp.value=''; }
}
function quickVoice(t) { postCmd({ type:'voice', text: t }); }

function startSpeech() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { document.getElementById('statusMsg').textContent = 'Browser SpeechRecognition unavailable; type command.'; return; }
  const rec = new SR();
  rec.lang = 'en-US';
  rec.onresult = (e) => {
    const txt = e.results[0][0].transcript;
    postCmd({ type:'voice', text: txt });
  };
  rec.start();
}

window.addEventListener('keydown', (e) => {
  if (document.activeElement.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  if (k === 'o') sendAction('TAKEOFF');
  else if (k === 'f') sendAction('FOLLOW_TOGGLE');
  else if (k === 'l') sendAction('LAND');
  else if (k === 'h') sendAction('HOVER');
  else if (k === 'n') sendAction('RANDOM_OBSTACLES');
  else if (k === 'p') sendAction('TOGGLE_PERSON');
  else if (k === 'm') sendAction('TOGGLE_NAV_MODE');
  else if (k === 'c') sendAction('TOGGLE_CV_MODE');
  else if (k === 'g') sendAction('TOGGLE_WIND');
  else if (k === 'v') sendAction('CYCLE_WEATHER');
  else if (k === 'x') sendAction('ESTOP');
  else if (k === 'r') sendAction('RESET');
  else if (k === 'w') sendVel(1.2,0,0,0);
  else if (k === 's') sendVel(-1.2,0,0,0);
  else if (k === 'a') sendVel(0,-1.2,0,0);
  else if (k === 'd') sendVel(0,1.2,0,0);
});

function drawArena(s) {
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = '#0d131a';
  ctx.fillRect(0, 0, w, h);

  const [minX, minY, maxX, maxY] = s.bounds;
  const spanX = Math.max(10, maxX - minX + 12);
  const spanY = Math.max(10, maxY - minY + 12);
  const scale = Math.min(w / spanX, h / spanY);
  const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5;
  const toPx = (wx, wy) => [w * 0.5 + (wx - cx) * scale, h * 0.5 - (wy - cy) * scale];

  // SUMO Roads
  ctx.strokeStyle = '#253141';
  ctx.lineWidth = Math.max(3, 3.2 * scale * 0.35);
  for (const road of s.roads) {
    ctx.beginPath();
    road.forEach(([rx, ry], idx) => {
      const [px, py] = toPx(rx, ry);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Instructor breadcrumb trail (for corner pursuit)
  if (s.tail && s.tail.breadcrumbs && s.tail.breadcrumbs.length > 1) {
    ctx.strokeStyle = 'rgba(251,146,60,0.65)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.tail.breadcrumbs.forEach(([bx, by], i) => {
      const [px, py] = toPx(bx, by);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Drone trail
  if (s.trail.length > 1) {
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.trail.forEach(([tx, ty], i) => {
      const [px, py] = toPx(tx, ty);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Random obstacles (buildings, trees, crates, pillars)
  for (const o of s.obstacles) {
    const [ox, oy] = toPx(o.x, o.y);
    const r = Math.max(4, o.r * scale);
    ctx.strokeStyle = 'rgba(248,113,113,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(ox, oy, r + 2.4 * scale, 0, Math.PI * 2); ctx.stroke();

    if (o.kind === 'building') {
      ctx.fillStyle = '#475569';
      ctx.fillRect(ox - r, oy - r, r * 2, r * 2);
      ctx.fillStyle = '#64748b';
      ctx.fillRect(ox - r * 0.8, oy - r * 0.8 - 4, r * 1.6, r * 1.6);
      ctx.strokeStyle = '#94a3b8';
      ctx.strokeRect(ox - r, oy - r, r * 2, r * 2);
    } else if (o.kind === 'crate') {
      ctx.fillStyle = '#d97706';
      ctx.fillRect(ox - r, oy - r, r * 2, r * 2);
    } else {
      ctx.fillStyle = o.kind === 'tree' ? '#22c55e' : '#ef4444';
      ctx.beginPath(); ctx.arc(ox, oy, r, 0, Math.PI * 2); ctx.fill();
    }
  }

  // SUMO Vehicles (cars, vans, trucks)
  for (const v of s.vehicles) {
    const [vx, vy] = toPx(v.x, v.y);
    ctx.fillStyle = v.type === 'truck' ? '#f87171' : (v.type === 'van' ? '#facc15' : '#60a5fa');
    ctx.fillRect(vx - 6, vy - 4, 12, 8);
  }

  // Extra background pedestrians
  for (const ep of (s.extra_peds || [])) {
    const [ex, ey] = toPx(ep.x, ep.y);
    ctx.fillStyle = '#7dd3fc';
    ctx.beginPath(); ctx.arc(ex, ey, 4.5, 0, Math.PI * 2); ctx.fill();
  }

  // Walking Person
  const [px, py] = toPx(s.person.x, s.person.y);
  ctx.fillStyle = '#fb923c';
  ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = s.state === 'FOLLOW_TARGET' ? '#4ade80' : '#cbd5e1';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(px, py, 10, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = '#fed7aa';
  ctx.font = '11px sans-serif';
  ctx.fillText('PERSON', px - 20, py - 13);

  // Drone + LiDAR rays + FOV cone
  const [dx, dy] = toPx(s.drone.x, s.drone.y);
  const yawRad = s.drone.yaw_deg * Math.PI / 180;
  for (const ray of s.rays) {
    const wa = yawRad + ray.a;
    const [rx, ry] = toPx(s.drone.x + Math.cos(wa) * ray.d, s.drone.y + Math.sin(wa) * ray.d);
    ctx.strokeStyle = ray.d < 1.8 ? 'rgba(239,68,68,0.65)' : 'rgba(74,222,128,0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(dx, dy); ctx.lineTo(rx, ry); ctx.stroke();
  }

  // Drone FOV cone
  ctx.fillStyle = 'rgba(56,189,248,0.16)';
  ctx.beginPath();
  ctx.moveTo(dx, dy);
  const [f1x, f1y] = toPx(s.drone.x + Math.cos(yawRad - 0.48) * 10, s.drone.y + Math.sin(yawRad - 0.48) * 10);
  const [f2x, f2y] = toPx(s.drone.x + Math.cos(yawRad + 0.48) * 10, s.drone.y + Math.sin(yawRad + 0.48) * 10);
  ctx.lineTo(f1x, f1y); ctx.lineTo(f2x, f2y); ctx.closePath(); ctx.fill();

  // Drone body
  ctx.fillStyle = '#38bdf8';
  ctx.beginPath(); ctx.arc(dx, dy, 7, 0, Math.PI * 2); ctx.fill();
  const [nx, ny] = toPx(s.drone.x + Math.cos(yawRad) * 2.8, s.drone.y + Math.sin(yawRad) * 2.8);
  ctx.strokeStyle = '#4ade80';
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(dx, dy); ctx.lineTo(nx, ny); ctx.stroke();
  ctx.fillStyle = '#bae6fd';
  ctx.fillText(`DRONE (${s.drone.z.toFixed(1)}m)`, dx + 10, dy - 8);
}

async function poll() {
  try {
    const res = await fetch('/api/state');
    const s = await res.json();
    if (!s.state) return;
    document.getElementById('engineBadge').textContent = s.engine;
    document.getElementById('cvBadge').textContent = s.cv_mode || 'OpenCV HSV';
    document.getElementById('navBadge').textContent = s.nav_mode || 'TailController';
    if (s.tail) {
      document.getElementById('tailBadge').textContent = `${s.tail.state} (${s.tail.profile.toUpperCase()})`;
      document.getElementById('distVal').textContent = `${s.tail.est_dist.toFixed(1)}/${s.tail.target_dist.toFixed(1)}m`;
      document.getElementById('listenVal').textContent = s.tail.listening ? 'ACTIVE (NO WAKE-WORD)' : 'WAKE-WORD ("aero")';
    }
    document.getElementById('weatherBadge').textContent = (s.weather || 'day').toUpperCase();
    document.getElementById('stateBadge').textContent = s.state;
    document.getElementById('altVal').textContent = s.drone.z.toFixed(2) + 'm';
    document.getElementById('clrVal').textContent = s.min_clearance.toFixed(2) + 'm';
    document.getElementById('posVal').textContent = `(${s.drone.x.toFixed(1)}, ${s.drone.y.toFixed(1)}, ${s.drone.z.toFixed(1)}m)`;
    const nPeds = 1 + (s.extra_peds ? s.extra_peds.length : 0);
    document.getElementById('trafVal').textContent = `${s.vehicles.length} veh, ${nPeds} ped`;
    const wspd = s.wind && s.wind.enabled ? Math.hypot(s.wind.wx, s.wind.wy).toFixed(2) : 'OFF';
    document.getElementById('windVal').textContent = wspd === 'OFF' ? 'OFF' : `${wspd}m/s`;
    document.getElementById('colVal').textContent = s.collisions;
    document.getElementById('actVal').textContent = s.last_action;
    document.getElementById('voiceVal').textContent = s.last_voice || '-';
    document.getElementById('signVal').textContent = s.last_sign || '-';
    if (s.fpv_jpg) document.getElementById('fpvImg').src = 'data:image/jpeg;base64,' + s.fpv_jpg;
    drawArena(s);
  } catch (e) {}
}
setInterval(poll, 70);
poll();
</script>
</body>
</html>
"""


def make_handler(engine: WebSimEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                with engine._lock:
                    data = json.dumps(engine.latest_snapshot).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/api/command":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                resp = json.dumps(engine.handle_ui_command(payload)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            else:
                self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Browser Simulator (SUMO + CV + Voice + Sign)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP server port")
    parser.add_argument("--no-sumo", action="store_true", help="Use standalone SimWorld instead of SUMO")
    parser.add_argument("--obstacles", type=int, default=16, help="Number of random obstacles")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    cfg = load_config("config/default.yaml")
    engine = WebSimEngine(cfg=cfg, use_sumo=not args.no_sumo, num_obstacles=args.obstacles, seed=args.seed)
    engine.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    print(f"[WebSim] Serving at http://127.0.0.1:{args.port} (engine={'SUMO' if engine._sumo_active else 'SimWorld'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        engine.stop()


if __name__ == "__main__":
    main()
