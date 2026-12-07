"""PID visual servoing controller for target following."""

from __future__ import annotations

from dataclasses import dataclass

from core.commands import (
    CommandAction,
    CommandSource,
    Detection,
    DroneCommand,
    Priority,
    now_ms,
)


@dataclass(slots=True)
class PIDConfig:
    kp: float
    ki: float
    kd: float
    max_integral: float = 1.0


class PIDAxis:
    """Single-axis PID controller with deadband and anti-windup."""

    def __init__(self, cfg: PIDConfig, deadband: float = 0.08) -> None:
        self.cfg = cfg
        self.deadband = deadband
        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None

    def update(self, error: float, dt: float) -> float:
        if abs(error) < self.deadband:
            error = 0.0
        dt = max(dt, 1e-3)
        self._integral = max(
            -self.cfg.max_integral,
            min(self.cfg.max_integral, self._integral + error * dt),
        )
        derivative = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error
        return (
            self.cfg.kp * error
            + self.cfg.ki * self._integral
            + self.cfg.kd * derivative
        )


@dataclass(slots=True)
class VisualServoSettings:
    target_classes: tuple[str, ...] = ("person",)
    target_height_ratio: float = 0.48
    deadband: float = 0.08
    kp_yaw: float = 40.0
    ki_yaw: float = 0.0
    kd_yaw: float = 6.0
    kp_vz: float = 0.65
    ki_vz: float = 0.0
    kd_vz: float = 0.1
    kp_vx: float = 1.1
    ki_vx: float = 0.0
    kd_vx: float = 0.15
    coast_ms: int = 500
    lost_hover_ms: int = 3000


class VisualServoController:
    """Converts 2D target detections into smooth drone velocity commands."""

    def __init__(self, settings: VisualServoSettings | None = None) -> None:
        self.settings = settings or VisualServoSettings()
        self.yaw_pid = PIDAxis(
            PIDConfig(self.settings.kp_yaw, self.settings.ki_yaw, self.settings.kd_yaw),
            deadband=self.settings.deadband,
        )
        self.vz_pid = PIDAxis(
            PIDConfig(self.settings.kp_vz, self.settings.ki_vz, self.settings.kd_vz),
            deadband=self.settings.deadband,
        )
        self.vx_pid = PIDAxis(
            PIDConfig(self.settings.kp_vx, self.settings.ki_vx, self.settings.kd_vx),
            deadband=self.settings.deadband,
        )
        self.locked_track_id: int | None = None
        self._last_seen_ms: int | None = None
        self._last_step_ms: int | None = None
        self._last_vel: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.yaw_pid.reset()
        self.vz_pid.reset()
        self.vx_pid.reset()
        self.locked_track_id = None
        self._last_seen_ms = None
        self._last_step_ms = None
        self._last_vel = (0.0, 0.0, 0.0, 0.0)

    def select_target(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> Detection | None:
        candidates = [
            d for d in detections
            if not self.settings.target_classes or d.label in self.settings.target_classes
        ]
        if not candidates:
            return None

        if self.locked_track_id is not None:
            for d in candidates:
                if d.track_id == self.locked_track_id:
                    return d

        cx_frame = frame_width * 0.5
        cy_frame = frame_height * 0.5

        def score(d: Detection) -> float:
            cx, cy = d.center
            dist_norm = ((cx - cx_frame) ** 2 + (cy - cy_frame) ** 2) ** 0.5 / max(frame_width, 1)
            return d.confidence - 0.5 * dist_norm

        best = max(candidates, key=score)
        self.locked_track_id = best.track_id
        return best

    def compute(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        current_ms: int | None = None,
    ) -> tuple[DroneCommand | None, Detection | None]:
        """Compute either a VELOCITY command or FOLLOW_STOP on extended target loss."""
        ref_ms = now_ms() if current_ms is None else current_ms
        dt = 0.033 if self._last_step_ms is None else max(0.005, (ref_ms - self._last_step_ms) / 1000.0)
        self._last_step_ms = ref_ms

        target = self.select_target(detections, frame_width, frame_height)
        if target is not None:
            self._last_seen_ms = ref_ms
            cx, cy = target.center
            err_x = (cx - frame_width * 0.5) / max(frame_width * 0.5, 1.0)
            err_y = (frame_height * 0.5 - cy) / max(frame_height * 0.5, 1.0)
            height_ratio = target.height / max(frame_height, 1)
            err_dist = self.settings.target_height_ratio - height_ratio

            yaw_rate = self.yaw_pid.update(err_x, dt)
            vz = self.vz_pid.update(err_y, dt)
            vx = self.vx_pid.update(err_dist, dt)
            self._last_vel = (vx, 0.0, vz, yaw_rate)

            cmd = DroneCommand(
                action=CommandAction.VELOCITY,
                source=CommandSource.CV_TRACKER,
                priority=Priority.CV_TRACKER,
                params={
                    "vx": vx,
                    "vy": 0.0,
                    "vz": vz,
                    "yaw_rate": yaw_rate,
                    "track_id": target.track_id,
                    "target_class": target.label,
                },
                confidence=target.confidence,
                ttl_ms=350,
                timestamp_ms=ref_ms,
            )
            return cmd, target

        if self._last_seen_ms is None:
            self._last_seen_ms = ref_ms
            return None, None

        missing_ms = ref_ms - self._last_seen_ms
        if missing_ms < self.settings.coast_ms:
            decay = max(0.0, 1.0 - (missing_ms / max(self.settings.coast_ms, 1)))
            vx, vy, vz, yaw_rate = (v * decay for v in self._last_vel)
            return (
                DroneCommand(
                    action=CommandAction.VELOCITY,
                    source=CommandSource.CV_TRACKER,
                    priority=Priority.CV_TRACKER,
                    params={"vx": vx, "vy": vy, "vz": vz, "yaw_rate": yaw_rate},
                    ttl_ms=250,
                    timestamp_ms=ref_ms,
                ),
                None,
            )

        if missing_ms < self.settings.lost_hover_ms:
            self.yaw_pid.reset()
            self.vz_pid.reset()
            self.vx_pid.reset()
            return (
                DroneCommand(
                    action=CommandAction.VELOCITY,
                    source=CommandSource.CV_TRACKER,
                    priority=Priority.CV_TRACKER,
                    params={"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0},
                    ttl_ms=300,
                    timestamp_ms=ref_ms,
                ),
                None,
            )

        self.reset()
        return (
            DroneCommand(
                action=CommandAction.FOLLOW_STOP,
                source=CommandSource.FAILSAFE,
                priority=Priority.FAILSAFE,
                ttl_ms=500,
                timestamp_ms=ref_ms,
            ),
            None,
        )
