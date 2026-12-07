"""Priority command arbiter, TTL watchdog, and safety supervisor."""

from __future__ import annotations

from collections import deque

from core.commands import (
    CommandAction,
    CommandSource,
    DroneCommand,
    FlightState,
    Priority,
    now_ms,
)
from core.state_machine import FlightStateMachine, StateDecision


class CommandArbiter:
    """Resolves competing voice, sign, override, failsafe, and CV tracker commands."""

    def __init__(
        self,
        state_machine: FlightStateMachine,
        operator_lockout_ms: int = 1500,
    ) -> None:
        self.state_machine = state_machine
        self.operator_lockout_ms = operator_lockout_ms
        self._queue: deque[DroneCommand] = deque()
        self._active_velocity_cmd: DroneCommand | None = None
        self._cv_lockout_until_ms: int = 0

    def submit(self, cmd: DroneCommand) -> None:
        """Enqueue a normalized command for the next arbitration tick."""
        self._queue.append(cmd)

    def clear(self) -> None:
        self._queue.clear()

    def step(
        self,
        battery_pct: float,
        altitude_m: float,
        current_ms: int | None = None,
    ) -> list[StateDecision]:
        """Process queued commands by priority, enforce watchdogs, and return executed decisions."""
        ref_ms = now_ms() if current_ms is None else current_ms
        decisions: list[StateDecision] = []

        if self.state_machine.state == FlightState.LANDING and altitude_m <= 0.05:
            self.state_machine.notify_touchdown()
            self._active_velocity_cmd = None

        # Low-battery failsafe while airborne
        if (
            battery_pct <= self.state_machine.limits.low_battery_pct
            and self.state_machine.state in self.state_machine.FLYING_STATES
        ):
            self.submit(
                DroneCommand(
                    action=CommandAction.LAND,
                    source=CommandSource.FAILSAFE,
                    priority=Priority.FAILSAFE,
                    ttl_ms=2000,
                    timestamp_ms=ref_ms,
                )
            )

        if self._queue:
            # Drain and sort by descending priority, then earliest timestamp
            pending = [cmd for cmd in self._queue if not cmd.is_expired(ref_ms)]
            self._queue.clear()
            pending.sort(key=lambda c: (-int(c.priority or 0), c.timestamp_ms))

            for cmd in pending:
                if cmd.source == CommandSource.CV_TRACKER and ref_ms < self._cv_lockout_until_ms:
                    continue

                if cmd.source in {CommandSource.VOICE, CommandSource.SIGN, CommandSource.OVERRIDE}:
                    if cmd.action not in {
                        CommandAction.FOLLOW_START,
                        CommandAction.TAIL_COME_CLOSE,
                        CommandAction.TAIL_MONITOR_RANGE,
                    }:
                        self._cv_lockout_until_ms = ref_ms + self.operator_lockout_ms
                    else:
                        self._cv_lockout_until_ms = 0

                decision = self.state_machine.apply(cmd, current_ms=ref_ms)
                decisions.append(decision)

                if decision.accepted:
                    if decision.backend_call == "velocity":
                        self._active_velocity_cmd = cmd
                    elif decision.backend_call in {"hover", "land", "takeoff", "estop"}:
                        self._active_velocity_cmd = None

                    if cmd.action == CommandAction.ESTOP:
                        break

        # Watchdog: if active velocity command expired without renewal, brake to hover
        if (
            self._active_velocity_cmd is not None
            and self._active_velocity_cmd.is_expired(ref_ms)
            and self.state_machine.state in {FlightState.MANUAL_MOVE, FlightState.FOLLOW_TARGET}
        ):
            self._active_velocity_cmd = None
            if self.state_machine.state == FlightState.MANUAL_MOVE:
                hover_cmd = DroneCommand(
                    action=CommandAction.HOVER,
                    source=CommandSource.FAILSAFE,
                    priority=Priority.FAILSAFE,
                    timestamp_ms=ref_ms,
                )
                decisions.append(self.state_machine.apply(hover_cmd, current_ms=ref_ms))
            else:
                # In FOLLOW_TARGET, keep mode active but zero velocity cleanly
                decisions.append(
                    StateDecision(
                        state=self.state_machine.state,
                        accepted=True,
                        reason="CV command expired; zeroing velocity",
                        backend_call="velocity",
                        vx=0.0,
                        vy=0.0,
                        vz=0.0,
                        yaw_rate=0.0,
                    )
                )

        return decisions
