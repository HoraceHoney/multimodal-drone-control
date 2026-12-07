"""Flight controller backend protocol and factory."""

from __future__ import annotations

from typing import Any, Protocol

from core.commands import Telemetry


class DroneBackend(Protocol):
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def takeoff(self, altitude_m: float = 1.2) -> bool: ...
    def land(self) -> bool: ...
    def set_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float) -> None: ...
    def hover(self) -> None: ...
    def emergency_stop(self) -> None: ...
    def step(self, dt: float) -> None: ...
    def get_telemetry(self) -> Telemetry: ...


def create_backend(cfg: dict[str, Any]) -> DroneBackend:
    backend_type = str(cfg.get("type", "sim_webcam")).lower()
    if backend_type == "mavlink":
        from backends.mavlink_backend import MavlinkBackend

        return MavlinkBackend(connection_url=str(cfg.get("mavlink_url", "udp://:14540")))
    if backend_type == "tello":
        from backends.tello_backend import TelloBackend

        return TelloBackend()
    from backends.sim_webcam import SimWebcamBackend

    return SimWebcamBackend()
