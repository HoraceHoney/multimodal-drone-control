"""Flight state machine with safety guards and velocity clamping."""

from __future__ import annotations

from dataclasses import dataclass

from core.commands import (
    CommandAction,
    CommandSource,
    DroneCommand,
    FlightState,
    now_ms,
)


@dataclass(slots=True)
class SafetyLimits:
    max_vx: float = 0.8
    max_vy: float = 0.8
    max_vz: float = 0.5
    max_yaw_rate: float = 45.0
    low_battery_pct: float = 15.0
    takeoff_altitude_m: float = 1.2


@dataclass(slots=True)
class StateDecision:
    state: FlightState
    accepted: bool
    reason: str
    backend_call: str  # "none", "takeoff", "land", "hover", "velocity", "estop"
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0


def clamp(val: float, limit: float) -> float:
    return max(-limit, min(limit, val))


class FlightStateMachine:
    """Enforces safe state transitions across DISARMED, HOVER, MANUAL, FOLLOW, LANDING, and ESTOP."""

    FLYING_STATES = {
        FlightState.IDLE_HOVER,
        FlightState.MANUAL_MOVE,
        FlightState.FOLLOW_TARGET,
    }

    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self.state: FlightState = FlightState.DISARMED
        self.pending_confirmation: DroneCommand | None = None
        self.target_locked_id: int | None = None
        self.last_action_label: str = "DISARMED"
        self.instructor_listening: bool = False
        self.tail_profile: str = "monitor"  # "listen" | "monitor"

    def reset_from_estop(self) -> bool:
        """Reset EMERGENCY_STOP back to DISARMED explicitly."""
        if self.state == FlightState.EMERGENCY_STOP:
            self.state = FlightState.DISARMED
            self.pending_confirmation = None
            self.target_locked_id = None
            self.last_action_label = "RESET_TO_DISARMED"
            return True
        return False

    def notify_touchdown(self) -> None:
        """Transition LANDING -> DISARMED once altitude reaches ground."""
        if self.state == FlightState.LANDING:
            self.state = FlightState.DISARMED
            self.target_locked_id = None
            self.last_action_label = "TOUCHDOWN"

    def apply(self, cmd: DroneCommand, current_ms: int | None = None) -> StateDecision:
        ref_ms = now_ms() if current_ms is None else current_ms

        if cmd.action == CommandAction.ESTOP:
            self.state = FlightState.EMERGENCY_STOP
            self.pending_confirmation = None
            self.target_locked_id = None
            self.instructor_listening = False
            self.last_action_label = f"ESTOP ({cmd.source.value})"
            return StateDecision(self.state, True, "Emergency stop engaged", "estop")

        if self.state == FlightState.EMERGENCY_STOP:
            return StateDecision(
                self.state,
                False,
                "In EMERGENCY_STOP; explicit reset required",
                "none",
            )

        if cmd.action == CommandAction.CANCEL:
            self.pending_confirmation = None
            if self.state in self.FLYING_STATES:
                self.state = FlightState.IDLE_HOVER
                self.target_locked_id = None
                self.last_action_label = "CANCEL -> HOVER"
                return StateDecision(self.state, True, "Cancelled; hovering", "hover")
            self.last_action_label = "CANCEL"
            return StateDecision(self.state, True, "Pending command cancelled", "none")

        if cmd.action == CommandAction.CONFIRM:
            pending = self.pending_confirmation
            if pending is None or pending.is_expired(ref_ms):
                self.pending_confirmation = None
                return StateDecision(self.state, False, "No valid pending command", "none")
            self.pending_confirmation = None
            confirmed = DroneCommand(
                action=pending.action,
                source=pending.source,
                params=dict(pending.params),
                priority=pending.priority,
                confidence=pending.confidence,
                ttl_ms=pending.ttl_ms,
                requires_confirmation=False,
                timestamp_ms=ref_ms,
            )
            return self.apply(confirmed, current_ms=ref_ms)

        if cmd.action == CommandAction.TAKEOFF:
            if self.state != FlightState.DISARMED:
                return StateDecision(self.state, False, f"Cannot takeoff from {self.state.value}", "none")
            if cmd.requires_confirmation:
                self.pending_confirmation = cmd
                self.last_action_label = "CONFIRM_TAKEOFF?"
                return StateDecision(self.state, False, "Takeoff awaiting confirmation", "none")
            self.state = FlightState.IDLE_HOVER
            self.last_action_label = f"TAKEOFF ({cmd.source.value})"
            return StateDecision(self.state, True, "Taking off to hover", "takeoff")

        if cmd.action == CommandAction.LAND:
            if self.state in self.FLYING_STATES:
                self.state = FlightState.LANDING
                self.target_locked_id = None
                self.last_action_label = f"LAND ({cmd.source.value})"
                return StateDecision(self.state, True, "Landing", "land")
            return StateDecision(self.state, False, f"Cannot land from {self.state.value}", "none")

        if cmd.action == CommandAction.HOVER:
            if self.state in self.FLYING_STATES:
                self.state = FlightState.IDLE_HOVER
                self.target_locked_id = None
                self.last_action_label = f"HOVER ({cmd.source.value})"
                return StateDecision(self.state, True, "Hovering", "hover")
            return StateDecision(self.state, False, f"Ignored HOVER in {self.state.value}", "none")

        if cmd.action == CommandAction.FOLLOW_START:
            if self.state not in self.FLYING_STATES:
                return StateDecision(self.state, False, "Must be airborne to follow", "none")
            self.state = FlightState.FOLLOW_TARGET
            self.target_locked_id = cmd.params.get("track_id", self.target_locked_id)
            self.last_action_label = f"FOLLOW_START ({cmd.source.value})"
            return StateDecision(self.state, True, "Follow mode active", "hover")

        if cmd.action == CommandAction.FOLLOW_STOP:
            if self.state == FlightState.FOLLOW_TARGET:
                self.state = FlightState.IDLE_HOVER
                self.target_locked_id = None
                self.instructor_listening = False
                self.last_action_label = f"FOLLOW_STOP ({cmd.source.value})"
                return StateDecision(self.state, True, "Follow stopped; hovering", "hover")
            return StateDecision(self.state, False, "Not in FOLLOW_TARGET", "none")

        if cmd.action == CommandAction.TAIL_COME_CLOSE:
            if self.state not in self.FLYING_STATES:
                return StateDecision(self.state, False, "Must be airborne to approach instructor", "none")
            self.state = FlightState.FOLLOW_TARGET
            self.instructor_listening = True
            self.tail_profile = "listen"
            self.last_action_label = f"COME_CLOSE_LISTEN ({cmd.source.value})"
            return StateDecision(self.state, True, "Approaching instructor to listen", "none")

        if cmd.action == CommandAction.TAIL_MONITOR_RANGE:
            if self.state not in self.FLYING_STATES:
                return StateDecision(self.state, False, "Must be airborne to monitor", "none")
            self.state = FlightState.FOLLOW_TARGET
            self.instructor_listening = False
            self.tail_profile = "monitor"
            self.last_action_label = f"MONITOR_RANGE ({cmd.source.value})"
            return StateDecision(self.state, True, "Holding monitor stand-off range", "none")

        if cmd.action == CommandAction.VELOCITY:
            if self.state not in self.FLYING_STATES:
                return StateDecision(self.state, False, f"Velocity rejected in {self.state.value}", "none")

            if cmd.source == CommandSource.CV_TRACKER:
                if self.state != FlightState.FOLLOW_TARGET:
                    return StateDecision(self.state, False, "CV velocity requires FOLLOW_TARGET", "none")
                self.target_locked_id = cmd.params.get("track_id", self.target_locked_id)
            else:
                self.state = FlightState.MANUAL_MOVE
                self.target_locked_id = None

            vx = clamp(float(cmd.params.get("vx", 0.0)), self.limits.max_vx)
            vy = clamp(float(cmd.params.get("vy", 0.0)), self.limits.max_vy)
            vz = clamp(float(cmd.params.get("vz", 0.0)), self.limits.max_vz)
            yaw_rate = clamp(float(cmd.params.get("yaw_rate", 0.0)), self.limits.max_yaw_rate)
            self.last_action_label = f"VEL ({cmd.source.value})"
            return StateDecision(
                self.state,
                True,
                "Velocity setpoint applied",
                "velocity",
                vx=vx,
                vy=vy,
                vz=vz,
                yaw_rate=yaw_rate,
            )

        return StateDecision(self.state, False, f"Unknown action {cmd.action}", "none")
