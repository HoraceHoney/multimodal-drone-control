"""DJI Tello adapter (requires djitellopy)."""

from __future__ import annotations

from typing import Any

from core.commands import FlightState, Telemetry


class TelloBackend:
    """DJI Tello RC velocity adapter using djitellopy."""

    def __init__(self, max_speed_mps: float = 1.0, max_yaw_dps: float = 60.0) -> None:
        self.max_speed_mps = max_speed_mps
        self.max_yaw_dps = max_yaw_dps
        self._tello: Any = None
        self._telemetry = Telemetry()

    def connect(self) -> None:
        try:
            from djitellopy import Tello  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "djitellopy is required for TelloBackend. Install it with: pip install djitellopy"
            ) from exc

        self._tello = Tello()
        self._tello.connect()
        self._telemetry.battery_pct = float(self._tello.get_battery())

    def disconnect(self) -> None:
        if self._tello is not None:
            try:
                self._tello.send_rc_control(0, 0, 0, 0)
            finally:
                self._tello.end()
                self._tello = None

    def takeoff(self, altitude_m: float = 1.2) -> bool:
        if self._tello is None:
            return False
        self._tello.takeoff()
        self._telemetry.armed = True
        self._telemetry.z = altitude_m
        self._telemetry.state = FlightState.IDLE_HOVER
        return True

    def land(self) -> bool:
        if self._tello is None:
            return False
        self._tello.land()
        self._telemetry.armed = False
        self._telemetry.z = 0.0
        self._telemetry.state = FlightState.DISARMED
        return True

    @staticmethod
    def _to_rc(val: float, max_val: float) -> int:
        pct = int((val / max(max_val, 1e-4)) * 100.0)
        return max(-100, min(100, pct))

    def set_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float) -> None:
        if self._tello is None or not self._telemetry.armed:
            return
        lr = self._to_rc(vy, self.max_speed_mps)
        fb = self._to_rc(vx, self.max_speed_mps)
        ud = self._to_rc(vz, self.max_speed_mps)
        yaw = self._to_rc(yaw_rate, self.max_yaw_dps)
        self._tello.send_rc_control(lr, fb, ud, yaw)
        self._telemetry.vx = vx
        self._telemetry.vy = vy
        self._telemetry.vz = vz
        self._telemetry.yaw_rate = yaw_rate

    def hover(self) -> None:
        self.set_velocity(0.0, 0.0, 0.0, 0.0)

    def emergency_stop(self) -> None:
        if self._tello is not None:
            self._tello.emergency()
        self._telemetry.armed = False
        self._telemetry.state = FlightState.EMERGENCY_STOP

    def step(self, dt: float) -> None:
        if self._tello is not None:
            try:
                self._telemetry.battery_pct = float(self._tello.get_battery())
                self._telemetry.z = float(self._tello.get_height()) / 100.0
            except Exception:
                pass

    def get_telemetry(self) -> Telemetry:
        return self._telemetry
