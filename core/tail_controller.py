"""Long-distance instructor tailing controller with Re-ID, standoff/altitude hold, and corner pursuit."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from core.commands import (
    CommandAction,
    CommandSource,
    Detection,
    DroneCommand,
    Priority,
    now_ms,
)
from core.visual_servo import PIDAxis, PIDConfig
from perception.object_detector import extract_torso_histogram, histogram_similarity


class TailState(str, Enum):
    IDLE = "IDLE"
    LOCKED = "LOCKED"
    COASTING = "COASTING"
    CORNER_PURSUIT = "CORNER_PURSUIT"
    LOST = "LOST"


@dataclass(slots=True)
class TailSettings:
    standoff_distance_m: float = 4.5
    listen_standoff_m: float = 2.0
    cruise_altitude_m: float = 2.5
    listen_altitude_m: float = 1.6
    corner_climb_offset_m: float = 0.6
    person_height_m: float = 1.72
    focal_px: float = 470.0
    max_tail_speed: float = 2.6
    max_vz: float = 0.8
    max_yaw_rate: float = 55.0
    max_accel: float = 2.5
    min_reid_similarity: float = 0.58
    coast_ms: int = 600
    corner_pursuit_timeout_ms: int = 6000
    deadband: float = 0.05


@dataclass(slots=True)
class TailOutput:
    command: DroneCommand | None
    locked_target: Detection | None
    tail_state: TailState
    est_distance_m: float
    desired_standoff_m: float
    desired_altitude_m: float
    listening_mode: bool
    breadcrumbs: list[tuple[float, float]]


class TailController:
    """Maintains instructor identity, standoff distance, altitude, and corner pursuit."""

    def __init__(self, settings: TailSettings | None = None) -> None:
        self.settings = settings or TailSettings()
        self.tail_state: TailState = TailState.IDLE
        self.profile: str = "monitor"  # "monitor" | "listen"
        self.standoff_offset_m: float = 0.0

        self.yaw_pid = PIDAxis(PIDConfig(kp=48.0, ki=0.0, kd=6.0), deadband=self.settings.deadband)
        self.dist_pid = PIDAxis(PIDConfig(kp=0.95, ki=0.0, kd=0.18), deadband=0.25)

        self.locked_track_id: int | None = None
        self.locked_hist: np.ndarray | None = None
        self.est_distance_m: float = self.settings.standoff_distance_m
        self.breadcrumbs: deque[tuple[float, float]] = deque(maxlen=40)

        self._last_seen_ms: int | None = None
        self._last_step_ms: int | None = None
        self._last_vel: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_lateral_sign: float = 1.0
        self._prev_target_world: tuple[float, float, int] | None = None
        self._target_speed_fwd: float = 0.0

    def reset(self) -> None:
        self.tail_state = TailState.IDLE
        self.yaw_pid.reset()
        self.dist_pid.reset()
        self.locked_track_id = None
        self.locked_hist = None
        self.est_distance_m = self.desired_standoff_m
        self.breadcrumbs.clear()
        self._last_seen_ms = None
        self._last_step_ms = None
        self._last_vel = (0.0, 0.0, 0.0, 0.0)
        self._prev_target_world = None
        self._target_speed_fwd = 0.0

    def set_profile(self, profile: str) -> None:
        self.profile = "listen" if profile == "listen" else "monitor"

    def adjust_standoff(self, delta_m: float) -> float:
        base = self.settings.listen_standoff_m if self.profile == "listen" else self.settings.standoff_distance_m
        self.standoff_offset_m = max(1.5 - base, min(9.0 - base, self.standoff_offset_m + delta_m))
        return self.desired_standoff_m

    @property
    def desired_standoff_m(self) -> float:
        base = self.settings.listen_standoff_m if self.profile == "listen" else self.settings.standoff_distance_m
        return max(1.5, min(9.0, base + self.standoff_offset_m))

    @property
    def desired_altitude_m(self) -> float:
        return self.settings.listen_altitude_m if self.profile == "listen" else self.settings.cruise_altitude_m

    def _select_instructor(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        frame_width: int,
    ) -> Detection | None:
        persons = [d for d in detections if d.label == "person"]
        if not persons:
            return None

        # 1. Exact locked track_id match
        if self.locked_track_id is not None:
            for d in persons:
                if d.track_id == self.locked_track_id:
                    cand_hist = extract_torso_histogram(frame, d.bbox)
                    if self.locked_hist is None or cand_hist is None or histogram_similarity(self.locked_hist, cand_hist) >= 0.35:
                        if cand_hist is not None:
                            self.locked_hist = (
                                cand_hist if self.locked_hist is None else (0.85 * self.locked_hist + 0.15 * cand_hist)
                            )
                        return d

        # 2. If already locked onto an instructor appearance, ONLY re-acquire via strong Re-ID (never match a stranger)
        if self.locked_hist is not None:
            best_det: Detection | None = None
            best_sim = self.settings.min_reid_similarity
            for d in persons:
                cand_hist = extract_torso_histogram(frame, d.bbox)
                sim = histogram_similarity(self.locked_hist, cand_hist)
                if sim >= best_sim:
                    best_sim = sim
                    best_det = d
            if best_det is not None:
                self.locked_track_id = best_det.track_id
            return best_det

        # 3. Initial enrollment when no instructor signature exists yet
        cx_frame = frame_width * 0.5
        best = max(persons, key=lambda d: d.confidence - 0.5 * abs(d.center[0] - cx_frame) / max(frame_width, 1))
        self.locked_track_id = best.track_id
        self.locked_hist = extract_torso_histogram(frame, best.bbox)
        return best

    def _slew(self, target: float, prev: float, max_delta: float, limit: float) -> float:
        delta = max(-max_delta, min(max_delta, target - prev))
        return max(-limit, min(limit, prev + delta))

    def step(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw_deg: float,
        current_ms: int | None = None,
    ) -> TailOutput:
        ref_ms = now_ms() if current_ms is None else current_ms
        dt = 0.05 if self._last_step_ms is None else max(0.01, (ref_ms - self._last_step_ms) / 1000.0)
        self._last_step_ms = ref_ms
        h_img, w_img = frame.shape[:2]

        target = self._select_instructor(frame, detections, w_img)
        if target is not None:
            self.tail_state = TailState.LOCKED
            self._last_seen_ms = ref_ms

            cx, _ = target.center
            err_x = (cx - w_img * 0.5) / max(w_img * 0.5, 1.0)
            if abs(err_x) > 0.12:
                self._last_lateral_sign = 1.0 if err_x > 0 else -1.0

            raw_dist = (self.settings.person_height_m * self.settings.focal_px) / max(float(target.height), 12.0)
            raw_dist = max(0.8, min(25.0, raw_dist))
            self.est_distance_m = 0.65 * self.est_distance_m + 0.35 * raw_dist

            # Estimate world (tx, ty) of instructor and append breadcrumb
            bearing = math.radians(drone_yaw_deg) + math.atan2((cx - w_img * 0.5), self.settings.focal_px)
            tx = drone_x + math.cos(bearing) * self.est_distance_m
            ty = drone_y + math.sin(bearing) * self.est_distance_m

            if self._prev_target_world is not None:
                px_w, py_w, pt_ms = self._prev_target_world
                dt_w = max(0.05, (ref_ms - pt_ms) / 1000.0)
                if dt_w <= 1.0:
                    wvx = (tx - px_w) / dt_w
                    wvy = (ty - py_w) / dt_w
                    yaw_rad = math.radians(drone_yaw_deg)
                    fwd_spd = wvx * math.cos(yaw_rad) + wvy * math.sin(yaw_rad)
                    self._target_speed_fwd = 0.8 * self._target_speed_fwd + 0.2 * max(-0.8, min(2.2, fwd_spd))
            self._prev_target_world = (tx, ty, ref_ms)

            if not self.breadcrumbs or math.hypot(tx - self.breadcrumbs[-1][0], ty - self.breadcrumbs[-1][1]) >= 0.45:
                self.breadcrumbs.append((tx, ty))

            # Stand-off & cruise altitude control
            dist_err = self.est_distance_m - self.desired_standoff_m
            raw_vx = self.dist_pid.update(dist_err, dt) + (0.65 * self._target_speed_fwd if abs(dist_err) < 2.0 else 0.0)
            raw_vz = max(-self.settings.max_vz, min(self.settings.max_vz, (self.desired_altitude_m - drone_z) * 0.9))
            raw_yaw = self.yaw_pid.update(err_x, dt)

            max_dv = self.settings.max_accel * dt
            vx = self._slew(raw_vx, self._last_vel[0], max_dv, self.settings.max_tail_speed)
            vy = self._slew(0.0, self._last_vel[1], max_dv, self.settings.max_tail_speed)
            vz = max(-self.settings.max_vz, min(self.settings.max_vz, raw_vz))
            yaw_rate = max(-self.settings.max_yaw_rate, min(self.settings.max_yaw_rate, raw_yaw))
            self._last_vel = (vx, vy, vz, yaw_rate)

            cmd = DroneCommand(
                action=CommandAction.VELOCITY,
                source=CommandSource.CV_TRACKER,
                priority=Priority.CV_TRACKER,
                params={
                    "vx": vx,
                    "vy": vy,
                    "vz": vz,
                    "yaw_rate": yaw_rate,
                    "track_id": target.track_id,
                },
                confidence=target.confidence,
                ttl_ms=350,
                timestamp_ms=ref_ms,
            )
            return TailOutput(
                command=cmd,
                locked_target=target,
                tail_state=self.tail_state,
                est_distance_m=self.est_distance_m,
                desired_standoff_m=self.desired_standoff_m,
                desired_altitude_m=self.desired_altitude_m,
                listening_mode=(self.profile == "listen"),
                breadcrumbs=list(self.breadcrumbs),
            )

        # Target currently unseen
        if self._last_seen_ms is None:
            self._last_seen_ms = ref_ms
            self.tail_state = TailState.LOST
            return TailOutput(
                command=None,
                locked_target=None,
                tail_state=self.tail_state,
                est_distance_m=self.est_distance_m,
                desired_standoff_m=self.desired_standoff_m,
                desired_altitude_m=self.desired_altitude_m,
                listening_mode=(self.profile == "listen"),
                breadcrumbs=list(self.breadcrumbs),
            )

        missing_ms = ref_ms - self._last_seen_ms

        # Phase 1: Coasting briefly through occlusion flicker
        if missing_ms < self.settings.coast_ms:
            self.tail_state = TailState.COASTING
            decay = max(0.0, 1.0 - missing_ms / max(self.settings.coast_ms, 1))
            vx, vy, vz, yaw_rate = (v * decay for v in self._last_vel)
            cmd = DroneCommand(
                action=CommandAction.VELOCITY,
                source=CommandSource.CV_TRACKER,
                priority=Priority.CV_TRACKER,
                params={"vx": vx, "vy": vy, "vz": vz, "yaw_rate": yaw_rate},
                ttl_ms=250,
                timestamp_ms=ref_ms,
            )
            return TailOutput(
                command=cmd,
                locked_target=None,
                tail_state=self.tail_state,
                est_distance_m=self.est_distance_m,
                desired_standoff_m=self.desired_standoff_m,
                desired_altitude_m=self.desired_altitude_m,
                listening_mode=(self.profile == "listen"),
                breadcrumbs=list(self.breadcrumbs),
            )

        # Phase 2: Corner pursuit toward last-seen breadcrumb + climb to regain line-of-sight
        if missing_ms < self.settings.corner_pursuit_timeout_ms and self.breadcrumbs:
            self.tail_state = TailState.CORNER_PURSUIT
            bx, by = self.breadcrumbs[-1]
            dx_b = bx - drone_x
            dy_b = by - drone_y
            dist_b = math.hypot(dx_b, dy_b)

            yaw_rad = math.radians(drone_yaw_deg)
            fwd_b = dx_b * math.cos(yaw_rad) + dy_b * math.sin(yaw_rad)
            right_b = -dx_b * math.sin(yaw_rad) + dy_b * math.cos(yaw_rad)

            if dist_b > 0.8:
                speed = min(self.settings.max_tail_speed * 0.8, max(0.6, dist_b * 0.7))
                vx = (fwd_b / dist_b) * speed
                vy = (right_b / dist_b) * speed
                bearing_err = math.degrees(math.atan2(right_b, max(fwd_b, 0.2)))
                yaw_rate = max(-45.0, min(45.0, bearing_err * 1.4))
            else:
                # Reached corner: pivot in last known turn direction to look around the corner
                vx, vy = 0.0, 0.0
                yaw_rate = self._last_lateral_sign * 34.0

            pursuit_alt = self.desired_altitude_m + self.settings.corner_climb_offset_m
            vz = max(-self.settings.max_vz, min(self.settings.max_vz, (pursuit_alt - drone_z) * 0.9))
            self._last_vel = (vx, vy, vz, yaw_rate)

            cmd = DroneCommand(
                action=CommandAction.VELOCITY,
                source=CommandSource.CV_TRACKER,
                priority=Priority.CV_TRACKER,
                params={"vx": vx, "vy": vy, "vz": vz, "yaw_rate": yaw_rate},
                ttl_ms=300,
                timestamp_ms=ref_ms,
            )
            return TailOutput(
                command=cmd,
                locked_target=None,
                tail_state=self.tail_state,
                est_distance_m=self.est_distance_m,
                desired_standoff_m=self.desired_standoff_m,
                desired_altitude_m=pursuit_alt,
                listening_mode=(self.profile == "listen"),
                breadcrumbs=list(self.breadcrumbs),
            )

        # Phase 3: Lost (> timeout) -> Hover safely and wait for Re-ID or operator re-lock (do NOT switch to stranger)
        self.tail_state = TailState.LOST
        self.yaw_pid.reset()
        self.dist_pid.reset()
        self._last_vel = (0.0, 0.0, 0.0, 0.0)
        cmd = DroneCommand(
            action=CommandAction.VELOCITY,
            source=CommandSource.CV_TRACKER,
            priority=Priority.CV_TRACKER,
            params={"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0},
            ttl_ms=300,
            timestamp_ms=ref_ms,
        )
        return TailOutput(
            command=cmd,
            locked_target=None,
            tail_state=self.tail_state,
            est_distance_m=self.est_distance_m,
            desired_standoff_m=self.desired_standoff_m,
            desired_altitude_m=self.desired_altitude_m,
            listening_mode=(self.profile == "listen"),
            breadcrumbs=list(self.breadcrumbs),
        )
