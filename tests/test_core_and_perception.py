"""Comprehensive unit and integration tests for multimodal drone control."""

from __future__ import annotations

from backends.sim_webcam import SimWebcamBackend
from core.arbiter import CommandArbiter
from core.commands import (
    CommandAction,
    CommandSource,
    Detection,
    DroneCommand,
    FlightState,
    Priority,
)
from core.state_machine import FlightStateMachine, SafetyLimits
from core.visual_servo import VisualServoController, VisualServoSettings
from main import DroneApp, load_config
from perception.gesture_detector import (
    GestureClassifier,
    HandObservation,
    SignLabel,
    classify_hand_landmarks,
)
from perception.voice_listener import VoiceIntentParser


def _make_hand(
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    thumb_up: bool = False,
    point_dir: str | None = None,
) -> HandObservation:
    """Build synthetic normalized 21-point hand landmarks for deterministic gesture tests."""
    pts = [(0.5, 0.7)] * 21  # wrist at (0.5, 0.7)
    # Palm center / MCPs
    pts[2] = (0.44, 0.62)
    pts[3] = (0.43, 0.58)
    pts[4] = (0.42, 0.44) if thumb_up else (0.48, 0.58)
    pts[5] = (0.45, 0.52)
    pts[9] = (0.50, 0.50)
    pts[13] = (0.55, 0.52)
    pts[17] = (0.60, 0.55)

    def _finger(mcp_idx: int, pip_idx: int, tip_idx: int, extended: bool, x: float) -> None:
        if extended:
            pts[pip_idx] = (x, 0.40)
            pts[tip_idx] = (x, 0.25)
        else:
            pts[pip_idx] = (x, 0.48)
            pts[tip_idx] = (x, 0.62)

    _finger(5, 6, 8, index, 0.45)
    _finger(9, 10, 12, middle, 0.50)
    _finger(13, 14, 16, ring, 0.55)
    _finger(17, 18, 20, pinky, 0.60)

    if point_dir == "right":
        pts[6] = (0.58, 0.52)
        pts[8] = (0.78, 0.52)
    elif point_dir == "left":
        pts[6] = (0.35, 0.52)
        pts[8] = (0.18, 0.52)

    return HandObservation(landmarks=pts, handedness="Right", confidence=0.95)


def test_state_machine_and_arbiter_priority() -> None:
    sm = FlightStateMachine(SafetyLimits(max_vx=0.8, low_battery_pct=15.0))
    arb = CommandArbiter(sm, operator_lockout_ms=1500)

    # Cannot follow while disarmed
    arb.submit(DroneCommand(CommandAction.FOLLOW_START, CommandSource.VOICE, timestamp_ms=100))
    decs = arb.step(battery_pct=90.0, altitude_m=0.0, current_ms=100)
    assert decs[0].accepted is False
    assert sm.state == FlightState.DISARMED

    # Takeoff -> IDLE_HOVER
    arb.submit(DroneCommand(CommandAction.TAKEOFF, CommandSource.VOICE, timestamp_ms=200))
    arb.step(battery_pct=90.0, altitude_m=0.0, current_ms=200)
    assert sm.state == FlightState.IDLE_HOVER

    # Enable follow mode
    arb.submit(DroneCommand(CommandAction.FOLLOW_START, CommandSource.SIGN, timestamp_ms=300))
    arb.step(battery_pct=90.0, altitude_m=1.2, current_ms=300)
    assert sm.state == FlightState.FOLLOW_TARGET

    # Competing voice velocity + cv_tracker velocity: voice wins and locks out CV briefly
    arb.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.CV_TRACKER, params={"vx": 0.7}, timestamp_ms=400))
    arb.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.VOICE, params={"vy": -0.4}, ttl_ms=300, timestamp_ms=400))
    decs = arb.step(battery_pct=90.0, altitude_m=1.2, current_ms=400)
    assert len(decs) == 1
    assert decs[0].vy == -0.4
    assert sm.state == FlightState.MANUAL_MOVE

    # Expired manual velocity triggers watchdog hover
    decs = arb.step(battery_pct=90.0, altitude_m=1.2, current_ms=800)
    assert any(d.backend_call == "hover" for d in decs)
    assert sm.state == FlightState.IDLE_HOVER

    # Emergency stop overrides everything
    arb.submit(DroneCommand(CommandAction.VELOCITY, CommandSource.OVERRIDE, params={"vx": 0.5}, timestamp_ms=900))
    arb.submit(DroneCommand(CommandAction.ESTOP, CommandSource.SIGN, priority=Priority.ESTOP, timestamp_ms=900))
    arb.step(battery_pct=90.0, altitude_m=1.2, current_ms=900)
    assert sm.state == FlightState.EMERGENCY_STOP
    assert sm.reset_from_estop() is True
    assert sm.state == FlightState.DISARMED


def test_low_battery_failsafe_lands_drone() -> None:
    sm = FlightStateMachine(SafetyLimits(low_battery_pct=15.0))
    arb = CommandArbiter(sm)
    arb.submit(DroneCommand(CommandAction.TAKEOFF, CommandSource.OVERRIDE, timestamp_ms=100))
    arb.step(battery_pct=80.0, altitude_m=1.2, current_ms=100)
    assert sm.state == FlightState.IDLE_HOVER

    arb.step(battery_pct=14.0, altitude_m=1.2, current_ms=200)
    assert sm.state == FlightState.LANDING


def test_visual_servo_steering_and_loss_timeout() -> None:
    ctrl = VisualServoController(VisualServoSettings(coast_ms=300, lost_hover_ms=1000))
    # Person on right side and far away (small height ratio 0.2 < 0.48)
    det = Detection(bbox=(680, 200, 780, 308), label="person", confidence=0.9, track_id=1)
    cmd, locked = ctrl.compute([det], frame_width=960, frame_height=540, current_ms=100)
    assert locked is not None
    assert cmd is not None and cmd.action == CommandAction.VELOCITY
    assert cmd.params["yaw_rate"] > 0.0
    assert cmd.params["vx"] > 0.0

    # Target lost past lost_hover_ms -> FOLLOW_STOP
    cmd_lost, locked_lost = ctrl.compute([], frame_width=960, frame_height=540, current_ms=1200)
    assert locked_lost is None
    assert cmd_lost is not None and cmd_lost.action == CommandAction.FOLLOW_STOP


def test_voice_intent_parser() -> None:
    parser = VoiceIntentParser(wake_word="aero", require_wake_word=True)
    assert parser.parse("takeoff") is None  # missing wake word
    assert parser.parse("emergency stop").action == CommandAction.ESTOP  # bypasses wake word
    assert parser.parse("Aero, take off!").action == CommandAction.TAKEOFF
    assert parser.parse("aero follow me").action == CommandAction.FOLLOW_START
    move = parser.parse("aero move left")
    assert move is not None and move.action == CommandAction.VELOCITY and move.params["vy"] < 0
    assert parser.parse("aero land now").action == CommandAction.LAND


def test_gesture_classification_and_debounce() -> None:
    assert classify_hand_landmarks(_make_hand(True, True, True, True)) == SignLabel.OPEN_PALM
    assert classify_hand_landmarks(_make_hand(False, False, False, False)) == SignLabel.FIST
    assert classify_hand_landmarks(_make_hand(True, True, False, False)) == SignLabel.PEACE
    assert classify_hand_landmarks(_make_hand(False, False, False, False, thumb_up=True)) == SignLabel.THUMBS_UP
    assert classify_hand_landmarks(_make_hand(True, False, False, False, point_dir="right")) == SignLabel.POINT_RIGHT

    clf = GestureClassifier(hold_ms=500, estop_hold_ms=250, cooldown_ms=1500)
    palm = _make_hand(True, True, True, True)
    cmd1, ev1 = clf.update([palm], current_ms=1000)
    assert cmd1 is None and ev1 is not None and ev1.sign == SignLabel.OPEN_PALM
    cmd2, ev2 = clf.update([palm], current_ms=1550)
    assert cmd2 is not None and cmd2.action == CommandAction.HOVER and ev2.triggered is True
    # Cooldown prevents immediate re-trigger
    cmd3, _ = clf.update([palm], current_ms=1800)
    assert cmd3 is None

    # Two open palms trigger ESTOP faster (250 ms)
    cmd4, _ = clf.update([palm, palm], current_ms=2000)
    assert cmd4 is None
    cmd5, _ = clf.update([palm, palm], current_ms=2260)
    assert cmd5 is not None and cmd5.action == CommandAction.ESTOP


def test_sim_backend_and_headless_app_smoke() -> None:
    backend = SimWebcamBackend()
    backend.connect()
    backend.takeoff(1.2)
    backend.set_velocity(0.5, 0.0, 0.0, 0.0)
    for _ in range(10):
        backend.step(0.1)
    tel = backend.get_telemetry()
    assert tel.armed is True
    assert tel.x > 0.4
    backend.land()
    for _ in range(30):
        backend.step(0.1)
    assert backend.get_telemetry().armed is False

    cfg = load_config("config/default.yaml")
    cfg["camera"]["source"] = 99  # force synthetic camera cleanly
    cfg["voice"]["engine"] = "text"
    cfg["object_detector"]["engine"] = "opencv_hog"
    app = DroneApp(cfg)
    app.run(headless=True, max_frames=5)
