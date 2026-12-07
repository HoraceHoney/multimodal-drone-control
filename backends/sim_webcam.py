"""Simulated drone physics backend for webcam/headless testing."""

from __future__ import annotations

import math

from core.commands import FlightState, Telemetry


class SimWebcamBackend:
    """Integrates velocity commands into a virtual 3D drone state."""

    def __init__(self) -> None:
        self._telemetry = Telemetry()
        self._landing = False
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def takeoff(self, altitude_m: float = 1.2) -> bool:
        self._landing = False
        self._telemetry.armed = True
        self._telemetry.state = FlightState.IDLE_HOVER
        self._telemetry.z = max(self._telemetry.z, altitude_m)
        self._telemetry.vx = 0.0
        self._telemetry.vy = 0.0
        self._telemetry.vz = 0.0
        self._telemetry.yaw_rate = 0.0
        return True

    def land(self) -> bool:
        self._landing = True
        self._telemetry.state = FlightState.LANDING
        self._telemetry.vx = 0.0
        self._telemetry.vy = 0.0
        self._telemetry.vz = -0.55
        self._telemetry.yaw_rate = 0.0
        return True

    def set_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float) -> None:
        if not self._telemetry.armed or self._landing:
            return
        self._telemetry.vx = vx
        self._telemetry.vy = vy
        self._telemetry.vz = vz
        self._telemetry.yaw_rate = yaw_rate

    def hover(self) -> None:
        self._landing = False
        self._telemetry.vx = 0.0
        self._telemetry.vy = 0.0
        self._telemetry.vz = 0.0
        self._telemetry.yaw_rate = 0.0
        if self._telemetry.armed:
            self._telemetry.state = FlightState.IDLE_HOVER

    def emergency_stop(self) -> None:
        self._landing = False
        self._telemetry.armed = False
        self._telemetry.state = FlightState.EMERGENCY_STOP
        self._telemetry.vx = 0.0
        self._telemetry.vy = 0.0
        self._telemetry.vz = 0.0
        self._telemetry.yaw_rate = 0.0
        self._telemetry.z = 0.0

    def step(self, dt: float) -> None:
        dt = max(0.0, min(dt, 0.2))
        if not self._telemetry.armed:
            return

        yaw_rad = math.radians(self._telemetry.yaw_deg)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        # Body-frame (vx forward, vy right) -> world XY
        world_vx = self._telemetry.vx * cos_y - self._telemetry.vy * sin_y
        world_vy = self._telemetry.vx * sin_y + self._telemetry.vy * cos_y

        self._telemetry.x += world_vx * dt
        self._telemetry.y += world_vy * dt
        self._telemetry.z += self._telemetry.vz * dt
        self._telemetry.yaw_deg = (self._telemetry.yaw_deg + self._telemetry.yaw_rate * dt) % 360.0
        self._telemetry.battery_pct = max(0.0, self._telemetry.battery_pct - 0.015 * dt)

        if self._landing:
            if self._telemetry.z <= 0.03:
                self._telemetry.z = 0.0
                self._telemetry.vz = 0.0
                self._telemetry.armed = False
                self._landing = False
                self._telemetry.state = FlightState.DISARMED
        else:
            self._telemetry.z = max(0.15, min(25.0, self._telemetry.z))

    def get_telemetry(self) -> Telemetry:
        return self._telemetry
