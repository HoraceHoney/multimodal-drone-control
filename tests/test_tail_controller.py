"""Tests for Instructor Tailing, Appearance Re-ID, Corner Pursuit, and Listen/Monitor Gestures."""

from __future__ import annotations

import cv2
import numpy as np

from core.commands import CommandAction, Detection, FlightState
from core.tail_controller import TailController, TailSettings, TailState
from main import load_config
from perception.gesture_detector import (
    GestureClassifier,
    HandObservation,
    SignLabel,
    classify_hand_landmarks,
)
from web_sim import WebSimEngine, _hand_preset


def _make_colored_person_frame(shirt_bgr: tuple[int, int, int], bbox: tuple[int, int, int, int]) -> np.ndarray:
    frame = np.zeros((400, 560, 3), dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), shirt_bgr, -1)
    return frame


def test_appearance_reid_rejects_stranger_and_reacquires_instructor() -> None:
    ctrl = TailController(TailSettings(coast_ms=200, corner_pursuit_timeout_ms=1000, min_reid_similarity=0.55))
    inst_bbox = (240, 110, 310, 290)
    inst_frame = _make_colored_person_frame((20, 140, 255), inst_bbox)  # orange vest
    inst_det = Detection(bbox=inst_bbox, label="person", confidence=0.95, track_id=1)

    out1 = ctrl.step(inst_frame, [inst_det], drone_x=0.0, drone_y=0.0, drone_z=2.5, drone_yaw_deg=0.0, current_ms=1000)
    assert out1.tail_state == TailState.LOCKED
    assert out1.locked_target is not None and out1.locked_target.track_id == 1

    # Instructor vanishes; a blue-shirt stranger enters frame -> MUST NOT lock onto stranger!
    stranger_bbox = (250, 110, 320, 290)
    stranger_frame = _make_colored_person_frame((210, 80, 40), stranger_bbox)
    stranger_det = Detection(bbox=stranger_bbox, label="person", confidence=0.96, track_id=99)

    out2 = ctrl.step(stranger_frame, [stranger_det], drone_x=0.5, drone_y=0.0, drone_z=2.5, drone_yaw_deg=0.0, current_ms=1400)
    assert out2.locked_target is None
    assert out2.tail_state == TailState.CORNER_PURSUIT
    assert out2.desired_altitude_m > ctrl.settings.cruise_altitude_m  # climbs slightly for corner view

    # After corner timeout (>1000ms), transitions to LOST hover (still rejects stranger)
    out3 = ctrl.step(stranger_frame, [stranger_det], drone_x=1.0, drone_y=0.0, drone_z=2.5, drone_yaw_deg=0.0, current_ms=2200)
    assert out3.locked_target is None
    assert out3.tail_state == TailState.LOST
    assert out3.command is not None and out3.command.params["vx"] == 0.0

    # Original instructor reappears -> Re-ID matches and locks back onto instructor!
    reappear_det = Detection(bbox=(260, 110, 330, 290), label="person", confidence=0.91, track_id=55)
    out4 = ctrl.step(
        _make_colored_person_frame((20, 140, 255), reappear_det.bbox),
        [stranger_det, reappear_det],
        drone_x=1.0,
        drone_y=0.0,
        drone_z=2.5,
        drone_yaw_deg=0.0,
        current_ms=2350,
    )
    assert out4.tail_state == TailState.LOCKED
    assert out4.locked_target is not None and out4.locked_target.track_id == 55


def test_instructor_gestures_three_fingers_and_airborne_thumbs_up() -> None:
    three = _hand_preset("THREE_FINGERS")[0]
    assert classify_hand_landmarks(three) == SignLabel.THREE_FINGERS

    clf = GestureClassifier(hold_ms=0, cooldown_ms=100)
    # On ground: THUMBS_UP -> TAKEOFF
    clf.set_flight_status(airborne=False, follow_active=False)
    cmd_ground, _ = clf.update(_hand_preset("THUMBS_UP"), current_ms=100)
    assert cmd_ground is not None and cmd_ground.action == CommandAction.TAKEOFF

    # Airborne: THUMBS_UP -> TAIL_COME_CLOSE, THREE_FINGERS -> TAIL_MONITOR_RANGE
    clf.set_flight_status(airborne=True, follow_active=True)
    cmd_close, _ = clf.update(_hand_preset("THUMBS_UP"), current_ms=500)
    assert cmd_close is not None and cmd_close.action == CommandAction.TAIL_COME_CLOSE

    cmd_mon, _ = clf.update(_hand_preset("THREE_FINGERS"), current_ms=900)
    assert cmd_mon is not None and cmd_mon.action == CommandAction.TAIL_MONITOR_RANGE


def test_web_sim_instructor_listen_and_monitor_flow() -> None:
    cfg = load_config("config/default.yaml")
    engine = WebSimEngine(cfg=cfg, use_sumo=False, num_obstacles=6, seed=11)
    engine.start()
    try:
        assert engine.handle_ui_command({"type": "sign", "sign": "THUMBS_UP"})["ok"] is True
        # Wait briefly for loop step to process takeoff
        import time

        time.sleep(0.15)
        assert engine.state_machine.state == FlightState.IDLE_HOVER

        # Airborne THUMBS_UP -> Come Close & Listen (auto-enters FOLLOW_TARGET + listening_mode)
        r_close = engine.handle_ui_command({"type": "sign", "sign": "THUMBS_UP"})
        assert r_close["ok"] is True and "TAIL_COME_CLOSE" in r_close["msg"]
        time.sleep(0.15)
        assert engine.state_machine.instructor_listening is True
        assert engine.tail_controller.desired_standoff_m == engine.tail_controller.settings.listen_standoff_m

        # While listening closely, voice command works WITHOUT wake word "aero"
        r_direct = engine.handle_ui_command({"type": "voice", "text": "hover"})
        assert r_direct["ok"] is True and "HOVER" in r_direct["msg"]

        # THREE_FINGERS -> Monitor Range (restores 4.5m standoff + wake word)
        r_mon = engine.handle_ui_command({"type": "sign", "sign": "THREE_FINGERS"})
        assert r_mon["ok"] is True and "TAIL_MONITOR_RANGE" in r_mon["msg"]
        time.sleep(0.15)
        assert engine.state_machine.instructor_listening is False
        assert engine.tail_controller.desired_standoff_m == engine.tail_controller.settings.standoff_distance_m
    finally:
        engine.stop()
