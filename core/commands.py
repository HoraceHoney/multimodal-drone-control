"""Unified command protocol and shared data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any
import uuid


def now_ms() -> int:
    """Return monotonic epoch-like milliseconds for command timestamps and TTL checks."""
    return int(time.monotonic() * 1000)


class CommandSource(str, Enum):
    OVERRIDE = "override"
    FAILSAFE = "failsafe"
    VOICE = "voice"
    SIGN = "sign"
    CV_TRACKER = "cv_tracker"
    UI = "ui"


class CommandAction(str, Enum):
    ESTOP = "ESTOP"
    TAKEOFF = "TAKEOFF"
    LAND = "LAND"
    HOVER = "HOVER"
    VELOCITY = "VELOCITY"
    FOLLOW_START = "FOLLOW_START"
    FOLLOW_STOP = "FOLLOW_STOP"
    TAIL_COME_CLOSE = "TAIL_COME_CLOSE"
    TAIL_MONITOR_RANGE = "TAIL_MONITOR_RANGE"
    CONFIRM = "CONFIRM"
    CANCEL = "CANCEL"


class FlightState(str, Enum):
    DISARMED = "DISARMED"
    IDLE_HOVER = "IDLE_HOVER"
    MANUAL_MOVE = "MANUAL_MOVE"
    FOLLOW_TARGET = "FOLLOW_TARGET"
    LANDING = "LANDING"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class Priority:
    """Arbitration priority tiers (higher value wins)."""

    ESTOP = 1000
    FAILSAFE = 900
    OVERRIDE = 700
    OPERATOR = 500  # Voice & hand sign discrete commands
    CV_TRACKER = 200


SOURCE_DEFAULT_PRIORITY: dict[CommandSource, int] = {
    CommandSource.FAILSAFE: Priority.FAILSAFE,
    CommandSource.OVERRIDE: Priority.OVERRIDE,
    CommandSource.UI: Priority.OVERRIDE,
    CommandSource.VOICE: Priority.OPERATOR,
    CommandSource.SIGN: Priority.OPERATOR,
    CommandSource.CV_TRACKER: Priority.CV_TRACKER,
}


@dataclass(slots=True)
class DroneCommand:
    """Normalized command envelope emitted by all perception and control inputs."""

    action: CommandAction
    source: CommandSource
    params: dict[str, Any] = field(default_factory=dict)
    priority: int | None = None
    confidence: float = 1.0
    ttl_ms: int = 500
    requires_confirmation: bool = False
    timestamp_ms: int = field(default_factory=now_ms)
    cmd_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        if self.priority is None:
            if self.action == CommandAction.ESTOP:
                self.priority = Priority.ESTOP
            else:
                self.priority = SOURCE_DEFAULT_PRIORITY.get(self.source, Priority.OPERATOR)
        elif self.action == CommandAction.ESTOP:
            self.priority = max(self.priority, Priority.ESTOP)

    def is_expired(self, current_ms: int | None = None) -> bool:
        """Return True if the command TTL has elapsed."""
        if self.ttl_ms <= 0:
            return False
        ref = now_ms() if current_ms is None else current_ms
        return (ref - self.timestamp_ms) > self.ttl_ms


@dataclass(slots=True)
class Detection:
    """Single detected object in image pixel coordinates."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    label: str
    confidence: float
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])


@dataclass(slots=True)
class GestureEvent:
    """Debounced or candidate hand sign observation."""

    sign: str
    handedness: str
    confidence: float
    held_ms: int
    triggered: bool = False
    landmarks: list[tuple[float, float]] = field(default_factory=list)


@dataclass(slots=True)
class Telemetry:
    """Normalized drone state exposed by all DroneBackend implementations."""

    state: FlightState = FlightState.DISARMED
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw_deg: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0
    battery_pct: float = 100.0
    armed: bool = False
    target_locked_id: int | None = None
    last_voice: str = ""
    last_sign: str = ""
    last_action: str = "NONE"
