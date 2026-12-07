"""PX4 / ArduPilot MAVLink offboard adapter (requires pymavlink)."""

from __future__ import annotations

import math
from typing import Any

from core.commands import FlightState, Telemetry


class MavlinkBackend:
    """MAVLink velocity setpoint backend for PX4/ArduPilot hardware or Gazebo SITL."""

    def __init__(self, connection_url: str = "udp://:14540") -> None:
        self.connection_url = connection_url
        self._conn: Any = None
        self._telemetry = Telemetry()

    def connect(self) -> None:
        try:
            from pymavlink import mavutil  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pymavlink is required for MavlinkBackend. Install it with: pip install pymavlink"
            ) from exc

        self._conn = mavutil.mavlink_connection(self.connection_url)
        self._conn.wait_heartbeat(timeout=10)

    def disconnect(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def takeoff(self, altitude_m: float = 1.2) -> bool:
        if self._conn is None:
            return False
        from pymavlink import mavutil  # type: ignore

        self._conn.arducopter_arm()
        self._conn.mav.command_long_send(
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            0,
            0, 0, 0, 0, 0, 0,
            altitude_m,
        )
        self._telemetry.armed = True
        self._telemetry.state = FlightState.IDLE_HOVER
        return True

    def land(self) -> bool:
        if self._conn is None:
            return False
        from pymavlink import mavutil  # type: ignore

        self._conn.mav.command_long_send(
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_CMD_NAV_LAND,
            0,
            0, 0, 0, 0, 0, 0, 0,
        )
        self._telemetry.state = FlightState.LANDING
        return True

    def set_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float) -> None:
        if self._conn is None:
            return
        from pymavlink import mavutil  # type: ignore

        # Body NED frame: x forward, y right, z down (so vz_ned = -vz_up)
        type_mask = 0b0000011111000111
        self._conn.mav.set_position_target_local_ned_send(
            0,
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_FRAME_BODY_NED,
            type_mask,
            0, 0, 0,
            vx, vy, -vz,
            0, 0, 0,
            0, math.radians(yaw_rate),
        )
        self._telemetry.vx = vx
        self._telemetry.vy = vy
        self._telemetry.vz = vz
        self._telemetry.yaw_rate = yaw_rate

    def hover(self) -> None:
        self.set_velocity(0.0, 0.0, 0.0, 0.0)

    def emergency_stop(self) -> None:
        if self._conn is None:
            return
        from pymavlink import mavutil  # type: ignore

        # MAV_CMD_COMPONENT_ARM_DISARM with force param 21196
        self._conn.mav.command_long_send(
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0,
            0, 21196, 0, 0, 0, 0, 0,
        )
        self._telemetry.armed = False
        self._telemetry.state = FlightState.EMERGENCY_STOP

    def step(self, dt: float) -> None:
        if self._conn is None:
            return
        msg = self._conn.recv_match(
            type=["LOCAL_POSITION_NED", "SYS_STATUS"],
            blocking=False,
        )
        if msg is None:
            return
        mtype = msg.get_type()
        if mtype == "LOCAL_POSITION_NED":
            self._telemetry.x = float(msg.x)
            self._telemetry.y = float(msg.y)
            self._telemetry.z = max(0.0, -float(msg.z))
        elif mtype == "SYS_STATUS" and msg.battery_remaining >= 0:
            self._telemetry.battery_pct = float(msg.battery_remaining)

    def get_telemetry(self) -> Telemetry:
        return self._telemetry
