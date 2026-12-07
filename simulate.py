"""End-to-end deterministic flight simulations for CV tracking, voice, sign, and failsafes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backends.sim_webcam import SimWebcamBackend
from core.arbiter import CommandArbiter
from core.commands import (
    CommandAction,
    CommandSource,
    Detection,
    DroneCommand,
    FlightState,
    GestureEvent,
    now_ms,
)
from core.state_machine import FlightStateMachine, SafetyLimits
from core.visual_servo import VisualServoController, VisualServoSettings
from perception.gesture_detector import GestureClassifier, HandObservation
from perception.voice_listener import VoiceIntentParser
from ui.hud import HudRenderer


@dataclass
class SimRecord:
    t: float
    x: float
    y: float
    z: float
    yaw_deg: float
    vx: float
    vy: float
    vz: float
    yaw_rate: float
    battery_pct: float
    state: str
    event: str = ""


def _hand_preset(name: str) -> HandObservation:
    """Create synthetic 21-point landmarks matching GestureClassifier signs."""
    pts = [(0.5, 0.7)] * 21
    pts[2] = (0.44, 0.62)
    pts[3] = (0.43, 0.58)
    pts[4] = (0.48, 0.58)
    pts[5] = (0.45, 0.52)
    pts[9] = (0.50, 0.50)
    pts[13] = (0.55, 0.52)
    pts[17] = (0.60, 0.55)

    def _set(pip: int, tip: int, extended: bool, x: float) -> None:
        pts[pip] = (x, 0.40 if extended else 0.48)
        pts[tip] = (x, 0.25 if extended else 0.62)

    if name == "OPEN_PALM":
        for p, t, x in ((6, 8, 0.45), (10, 12, 0.50), (14, 16, 0.55), (18, 20, 0.60)):
            _set(p, t, True, x)
    elif name == "PEACE":
        _set(6, 8, True, 0.45)
        _set(10, 12, True, 0.50)
        _set(14, 16, False, 0.55)
        _set(18, 20, False, 0.60)
    elif name == "FIST":
        for p, t, x in ((6, 8, 0.45), (10, 12, 0.50), (14, 16, 0.55), (18, 20, 0.60)):
            _set(p, t, False, x)
    return HandObservation(landmarks=pts, handedness="Right", confidence=0.96)


def _render_sim_frame(
    width: int,
    height: int,
    detections: list[Detection],
    t_sec: float,
    scenario_name: str,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (24, 28, 36)
    # Subtle ground grid
    for gx in range(0, width, 80):
        cv2.line(frame, (gx, 0), (gx, height), (34, 40, 50), 1)
    for gy in range(0, height, 80):
        cv2.line(frame, (0, gy), (width, gy), (34, 40, 50), 1)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cx = (x1 + x2) // 2
        head_r = max(10, (x2 - x1) // 3)
        cv2.circle(frame, (cx, y1 + head_r + 4), head_r, (205, 215, 225), -1)
        cv2.rectangle(frame, (x1 + 6, y1 + head_r * 2 + 6), (x2 - 6, y2), (145, 175, 210), -1)

    cv2.putText(
        frame,
        f"SIM SCENARIO: {scenario_name}  t={t_sec:.2f}s",
        (16, height - 118),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (160, 185, 210),
        1,
    )
    return frame


def run_scenario(
    name: str,
    duration_s: float,
    step_fn: Callable[[float, int, VoiceIntentParser, GestureClassifier, CommandArbiter, SimWebcamBackend], tuple[list[Detection], list[HandObservation], str]],
    record_video_path: Path | None = None,
) -> list[SimRecord]:
    dt = 0.05  # 20 Hz simulation
    steps = int(duration_s / dt)
    width, height = 960, 540

    sm = FlightStateMachine(SafetyLimits(max_vx=0.8, max_vy=0.8, max_vz=0.5, max_yaw_rate=45.0, low_battery_pct=15.0))
    arb = CommandArbiter(sm, operator_lockout_ms=1500)
    servo = VisualServoController(VisualServoSettings())
    parser = VoiceIntentParser(wake_word="aero", require_wake_word=True)
    gestures = GestureClassifier(hold_ms=500, estop_hold_ms=250, cooldown_ms=1500)
    backend = SimWebcamBackend()
    backend.connect()
    hud = HudRenderer()

    writer: cv2.VideoWriter | None = None
    if record_video_path is not None:
        record_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(record_video_path), fourcc, 20.0, (width, height))

    t0_ms = 1_000_000
    records: list[SimRecord] = []
    last_voice = ""
    last_sign = ""

    try:
        for i in range(steps):
            t_sec = i * dt
            cur_ms = t0_ms + int(t_sec * 1000)

            detections, hands, event_note = step_fn(t_sec, cur_ms, parser, gestures, arb, backend)

            gestures.set_follow_active(sm.state == FlightState.FOLLOW_TARGET)
            g_cmd, g_ev = gestures.update(hands, current_ms=cur_ms)
            if g_cmd is not None:
                arb.submit(g_cmd)
                last_sign = f"{g_ev.sign} -> {g_cmd.action.value}" if g_ev else g_cmd.action.value
                event_note = event_note or f"SIGN: {last_sign}"
            elif g_ev is not None:
                last_sign = g_ev.sign

            if event_note.startswith("VOICE:"):
                last_voice = event_note.replace("VOICE:", "").strip()

            locked_target = None
            if sm.state == FlightState.FOLLOW_TARGET:
                cv_cmd, locked_target = servo.compute(detections, width, height, current_ms=cur_ms)
                if cv_cmd is not None:
                    arb.submit(cv_cmd)
            else:
                servo.reset()

            backend.step(dt)
            tel = backend.get_telemetry()
            decisions = arb.step(battery_pct=tel.battery_pct, altitude_m=tel.z, current_ms=cur_ms)
            for dec in decisions:
                if not dec.accepted:
                    continue
                if dec.backend_call == "takeoff":
                    backend.takeoff(sm.limits.takeoff_altitude_m)
                elif dec.backend_call == "land":
                    backend.land()
                elif dec.backend_call == "hover":
                    backend.hover()
                elif dec.backend_call == "estop":
                    backend.emergency_stop()
                elif dec.backend_call == "velocity":
                    backend.set_velocity(dec.vx, dec.vy, dec.vz, dec.yaw_rate)

            tel = backend.get_telemetry()
            tel.state = sm.state
            tel.last_action = sm.last_action_label
            tel.last_voice = last_voice
            tel.last_sign = last_sign

            records.append(
                SimRecord(
                    t=t_sec,
                    x=tel.x,
                    y=tel.y,
                    z=tel.z,
                    yaw_deg=tel.yaw_deg,
                    vx=tel.vx,
                    vy=tel.vy,
                    vz=tel.vz,
                    yaw_rate=tel.yaw_rate,
                    battery_pct=tel.battery_pct,
                    state=sm.state.value,
                    event=event_note,
                )
            )

            if writer is not None:
                raw_frame = _render_sim_frame(width, height, detections, t_sec, name)
                hud_frame = hud.render(
                    frame=raw_frame,
                    telemetry=tel,
                    detections=detections,
                    locked_target=locked_target,
                    hands=hands,
                    gesture_event=g_ev,
                    engines={"detector": "sim_oracle", "gesture": "sim_hands", "voice": "sim_parser"},
                )
                writer.write(hud_frame)
    finally:
        if writer is not None:
            writer.release()
        backend.disconnect()

    return records


def scenario_follow_and_override(
    t: float,
    cur_ms: int,
    parser: VoiceIntentParser,
    _gestures: GestureClassifier,
    arb: CommandArbiter,
    _backend: SimWebcamBackend,
) -> tuple[list[Detection], list[HandObservation], str]:
    event = ""
    # Voice takeoff at t=0.2s
    if abs(t - 0.20) < 1e-6:
        cmd = parser.parse("aero takeoff", current_ms=cur_ms)
        if cmd:
            arb.submit(cmd)
            event = "VOICE: aero takeoff"

    # Peace sign held 1.0s -> 1.6s to toggle FOLLOW_TARGET
    hands: list[HandObservation] = []
    if 1.0 <= t <= 1.6:
        hands = [_hand_preset("PEACE")]
    # Fist held 8.2s -> 8.8s to trigger LAND
    elif 8.2 <= t <= 8.8:
        hands = [_hand_preset("FIST")]

    # Voice strafe-left override at t=5.5s
    if abs(t - 5.50) < 1e-6:
        cmd = parser.parse("aero move left", current_ms=cur_ms)
        if cmd:
            arb.submit(cmd)
            event = "VOICE: aero move left"

    # Simulated walking person moving right, forward (smaller bbox), and up
    cx = 480 + int(190 * math.sin(max(0.0, t - 1.5) * 0.9))
    cy = 270 - int(45 * math.sin(max(0.0, t - 1.5) * 0.6))
    box_h = int(200 - 45 * math.sin(max(0.0, t - 1.5) * 0.5))
    box_w = max(50, int(box_h * 0.42))
    det = Detection(
        bbox=(cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2),
        label="person",
        confidence=0.94,
        track_id=1,
    )
    return [det], hands, event


def scenario_target_loss_recovery(
    t: float,
    cur_ms: int,
    parser: VoiceIntentParser,
    _gestures: GestureClassifier,
    arb: CommandArbiter,
    _backend: SimWebcamBackend,
) -> tuple[list[Detection], list[HandObservation], str]:
    event = ""
    if abs(t - 0.20) < 1e-6:
        arb.submit(parser.parse("aero takeoff", current_ms=cur_ms))
        event = "VOICE: aero takeoff"
    elif abs(t - 0.80) < 1e-6:
        arb.submit(parser.parse("aero follow me", current_ms=cur_ms))
        event = "VOICE: aero follow me"

    # Target visible 0.8s..2.5s, then disappears 2.5s..6.5s (>3.0s lost_hover_ms)
    if 0.8 <= t <= 2.5:
        det = Detection(bbox=(580, 170, 660, 350), label="person", confidence=0.92, track_id=2)
        return [det], [], event
    return [], [], event


def scenario_emergency_and_low_battery(
    t: float,
    cur_ms: int,
    parser: VoiceIntentParser,
    _gestures: GestureClassifier,
    arb: CommandArbiter,
    backend: SimWebcamBackend,
) -> tuple[list[Detection], list[HandObservation], str]:
    event = ""
    if abs(t - 0.20) < 1e-6:
        arb.submit(parser.parse("aero takeoff", current_ms=cur_ms))
        event = "VOICE: aero takeoff"
    elif abs(t - 1.00) < 1e-6:
        arb.submit(parser.parse("aero move forward", current_ms=cur_ms))
        event = "VOICE: aero move forward"

    hands: list[HandObservation] = []
    # Two open palms held 1.4s -> 1.8s -> triggers ESTOP in 250ms
    if 1.4 <= t <= 1.8:
        palm = _hand_preset("OPEN_PALM")
        hands = [palm, palm]

    # Explicit reset and re-takeoff at t=2.6s, then drain battery at t=3.8s to test failsafe
    if abs(t - 2.60) < 1e-6:
        arb.state_machine.reset_from_estop()
        arb.submit(DroneCommand(CommandAction.TAKEOFF, CommandSource.OVERRIDE, timestamp_ms=cur_ms))
        event = "OVERRIDE: reset & takeoff"
    if abs(t - 3.80) < 1e-6:
        backend.get_telemetry().battery_pct = 12.0
        event = "FAULT: battery=12%"

    return [], hands, event


def save_plots(results: dict[str, list[SimRecord]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)

    titles = [
        ("follow_and_override", "Scenario 1: Follow + Voice/Sign Override"),
        ("target_loss_recovery", "Scenario 2: Target Loss Failsafe Timeout"),
        ("emergency_and_low_battery", "Scenario 3: Two-Palm E-Stop + Low-Battery Land"),
    ]

    for row, (key, title) in enumerate(titles):
        recs = results[key]
        ts = [r.t for r in recs]
        xs = [r.x for r in recs]
        ys = [r.y for r in recs]
        zs = [r.z for r in recs]
        vxs = [r.vx for r in recs]
        vys = [r.vy for r in recs]
        yaws = [r.yaw_rate for r in recs]

        # Left column: 2D path + altitude
        ax_pos = axes[row, 0]
        ax_pos.plot(ts, zs, label="Altitude z (m)", color="#1f77b4", linewidth=2)
        ax_pos.plot(ts, xs, label="World X (m)", color="#2ca02c", linestyle="--")
        ax_pos.plot(ts, ys, label="World Y (m)", color="#ff7f0e", linestyle=":")
        ax_pos.set_title(title)
        ax_pos.set_xlabel("Time (s)")
        ax_pos.set_ylabel("Meters")
        ax_pos.grid(True, alpha=0.3)
        ax_pos.legend(loc="upper right", fontsize=8)

        # Annotate state transitions
        prev_state = None
        for r in recs:
            if r.state != prev_state:
                ax_pos.axvline(r.t, color="gray", alpha=0.35, linestyle="-.")
                ax_pos.text(r.t + 0.08, max(zs) * 0.88 + 0.1, r.state, fontsize=7, rotation=90, va="top")
                prev_state = r.state

        # Right column: commanded velocities
        ax_vel = axes[row, 1]
        ax_vel.plot(ts, vxs, label="vx (m/s)", color="#d62728")
        ax_vel.plot(ts, vys, label="vy (m/s)", color="#9467bd")
        ax_vel.plot(ts, [yr / 45.0 for yr in yaws], label="yaw_rate / 45", color="#17becf")
        ax_vel.set_title(f"{title} — Control Signals")
        ax_vel.set_xlabel("Time (s)")
        ax_vel.set_ylabel("Normalized / m/s")
        ax_vel.grid(True, alpha=0.3)
        ax_vel.legend(loc="upper right", fontsize=8)

    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def summarize(name: str, recs: list[SimRecord]) -> None:
    transitions = []
    prev = None
    for r in recs:
        if r.state != prev:
            transitions.append(f"{r.t:.2f}s:{r.state}")
            prev = r.state
    events = [f"{r.t:.2f}s({r.event})" for r in recs if r.event]
    final = recs[-1]
    max_z = max(r.z for r in recs)
    dist_xy = math.hypot(final.x, final.y)
    print(f"=== {name} ===")
    print(f"  Transitions : {' -> '.join(transitions)}")
    print(f"  Events      : {', '.join(events)}")
    print(
        f"  Final Pose  : x={final.x:.2f}m, y={final.y:.2f}m, z={final.z:.2f}m, "
        f"yaw={final.yaw_deg:.1f}deg, max_z={max_z:.2f}m, net_xy={dist_xy:.2f}m, "
        f"bat={final.battery_pct:.1f}%, state={final.state}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal drone flight simulation scenarios.")
    parser.add_argument("--out-dir", default="outputs", help="Directory for simulation plots and video")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    results = {
        "follow_and_override": run_scenario(
            "Follow + Voice/Sign Override",
            duration_s=11.5,
            step_fn=scenario_follow_and_override,
            record_video_path=out_dir / "sim_follow_override.avi",
        ),
        "target_loss_recovery": run_scenario(
            "Target Loss Recovery",
            duration_s=6.8,
            step_fn=scenario_target_loss_recovery,
        ),
        "emergency_and_low_battery": run_scenario(
            "E-Stop + Low-Battery Failsafe",
            duration_s=7.2,
            step_fn=scenario_emergency_and_low_battery,
        ),
    }

    for key, recs in results.items():
        summarize(key, recs)

    plot_path = out_dir / "sim_results.png"
    save_plots(results, plot_path)
    print(f"\nSaved plot : {plot_path.resolve()}")
    print(f"Saved video: {(out_dir / 'sim_follow_override.avi').resolve()}")


if __name__ == "__main__":
    main()
