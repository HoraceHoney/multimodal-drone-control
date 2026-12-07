"""Hand sign recognition (MediaPipe Hands) and temporal gesture debouncer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.commands import (
    CommandAction,
    CommandSource,
    DroneCommand,
    GestureEvent,
    Priority,
    now_ms,
)


class SignLabel:
    NONE = "NONE"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    PEACE = "PEACE"
    THUMBS_UP = "THUMBS_UP"
    THREE_FINGERS = "THREE_FINGERS"
    POINT_LEFT = "POINT_LEFT"
    POINT_RIGHT = "POINT_RIGHT"
    POINT_UP = "POINT_UP"
    POINT_DOWN = "POINT_DOWN"
    TWO_PALMS = "TWO_PALMS"


@dataclass(slots=True)
class HandObservation:
    """21 normalized (x, y) landmarks in [0, 1] image coordinates."""

    landmarks: list[tuple[float, float]]
    handedness: str = "Right"
    confidence: float = 1.0


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify_hand_landmarks(obs: HandObservation) -> str:
    """Classify 21-point hand landmarks into a discrete drone sign."""
    pts = obs.landmarks
    if len(pts) < 21:
        return SignLabel.NONE

    wrist = pts[0]
    palm_size = max(_dist(wrist, pts[9]), 1e-4)

    # Finger extension via tip-to-wrist vs pip-to-wrist distance
    finger_extended = []
    for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip_d = _dist(pts[tip_idx], wrist)
        pip_d = _dist(pts[pip_idx], wrist)
        finger_extended.append(tip_d > pip_d * 1.12 and tip_d > palm_size * 0.9)

    index_up, middle_up, ring_up, pinky_up = finger_extended

    # Thumb extension: tip far from index MCP (5) and pinky MCP (17)
    thumb_tip = pts[4]
    thumb_ip = pts[3]
    thumb_out = _dist(thumb_tip, pts[5]) > palm_size * 0.55 and _dist(thumb_tip, pts[17]) > _dist(thumb_ip, pts[17])
    thumb_pointing_up = (pts[2][1] - thumb_tip[1]) > palm_size * 0.35

    # Open palm: all 4 fingers extended
    if index_up and middle_up and ring_up and pinky_up:
        return SignLabel.OPEN_PALM

    # Three fingers up (monitor range): index + middle + ring extended, pinky folded
    if index_up and middle_up and ring_up and not pinky_up:
        return SignLabel.THREE_FINGERS

    # Thumbs up: all 4 fingers folded and thumb pointing strongly upward
    if not any(finger_extended) and thumb_pointing_up and _dist(thumb_tip, pts[5]) > palm_size * 0.25:
        return SignLabel.THUMBS_UP

    # Fist: all 4 fingers folded and thumb tucked
    if not any(finger_extended) and not thumb_out:
        return SignLabel.FIST

    # Peace / Victory: index + middle extended, ring + pinky folded
    if index_up and middle_up and not ring_up and not pinky_up:
        return SignLabel.PEACE

    # Index point: only index extended -> classify direction
    if index_up and not middle_up and not ring_up and not pinky_up:
        dx = pts[8][0] - pts[5][0]
        dy = pts[8][1] - pts[5][1]
        if abs(dx) > abs(dy):
            return SignLabel.POINT_RIGHT if dx > 0 else SignLabel.POINT_LEFT
        return SignLabel.POINT_DOWN if dy > 0 else SignLabel.POINT_UP

    return SignLabel.NONE


@dataclass
class GestureClassifier:
    """Debounces raw frame-by-frame signs and maps held gestures to DroneCommands."""

    hold_ms: int = 500
    estop_hold_ms: int = 250
    cooldown_ms: int = 1500
    nudge_speed: float = 0.4
    nudge_ttl_ms: int = 350
    ml_model_path: str | Path | None = None
    ml_min_confidence: float = 0.70

    _candidate_sign: str = field(default=SignLabel.NONE, init=False)
    _candidate_since_ms: int = field(default=0, init=False)
    _last_discrete_trigger_ms: dict[str, int] = field(default_factory=dict, init=False)
    _follow_active_hint: bool = field(default=False, init=False)
    _airborne_hint: bool = field(default=False, init=False)
    _ml_predictor: Any = field(default=None, init=False)
    classifier_mode: str = field(default="rules", init=False)

    def __post_init__(self) -> None:
        if self.ml_model_path:
            p = Path(self.ml_model_path)
            if p.exists():
                try:
                    from ml.sign_model import TorchSignPredictor

                    self._ml_predictor = TorchSignPredictor(p)
                    self.classifier_mode = "pytorch_mlp"
                except Exception:
                    self._ml_predictor = None
                    self.classifier_mode = "rules"

    def set_follow_active(self, active: bool) -> None:
        self._follow_active_hint = active

    def set_flight_status(self, airborne: bool, follow_active: bool) -> None:
        self._airborne_hint = airborne
        self._follow_active_hint = follow_active

    def _classify_one(self, hand: HandObservation) -> str:
        if self._ml_predictor is not None:
            label, conf = self._ml_predictor.predict(hand.landmarks)
            return label if conf >= self.ml_min_confidence else SignLabel.NONE
        return classify_hand_landmarks(hand)

    def update(
        self,
        hands: list[HandObservation],
        current_ms: int | None = None,
    ) -> tuple[DroneCommand | None, GestureEvent | None]:
        ref_ms = now_ms() if current_ms is None else current_ms
        if not hands:
            self._candidate_sign = SignLabel.NONE
            return None, None

        per_hand = [(h, self._classify_one(h)) for h in hands]
        open_palms = [s for _, s in per_hand if s == SignLabel.OPEN_PALM]
        if len(open_palms) >= 2:
            raw_sign = SignLabel.TWO_PALMS
            primary_hand = per_hand[0][0]
        else:
            raw_sign = per_hand[0][1]
            primary_hand = per_hand[0][0]

        if raw_sign == SignLabel.NONE:
            self._candidate_sign = SignLabel.NONE
            return None, None

        if raw_sign != self._candidate_sign:
            self._candidate_sign = raw_sign
            self._candidate_since_ms = ref_ms

        held_ms = ref_ms - self._candidate_since_ms
        required_ms = self.estop_hold_ms if raw_sign == SignLabel.TWO_PALMS else self.hold_ms
        event = GestureEvent(
            sign=raw_sign,
            handedness=primary_hand.handedness,
            confidence=primary_hand.confidence,
            held_ms=held_ms,
            triggered=False,
            landmarks=primary_hand.landmarks,
        )

        if held_ms < required_ms:
            return None, event

        is_continuous = raw_sign in {
            SignLabel.POINT_LEFT,
            SignLabel.POINT_RIGHT,
            SignLabel.POINT_UP,
            SignLabel.POINT_DOWN,
        }
        if not is_continuous:
            last_trig = self._last_discrete_trigger_ms.get(raw_sign, -10**9)
            if (ref_ms - last_trig) < self.cooldown_ms:
                return None, event
            self._last_discrete_trigger_ms[raw_sign] = ref_ms

        cmd = self._sign_to_command(raw_sign, primary_hand.confidence, ref_ms)
        if cmd is not None:
            event.triggered = True
        return cmd, event

    def _sign_to_command(self, sign: str, confidence: float, ref_ms: int) -> DroneCommand | None:
        if sign == SignLabel.TWO_PALMS:
            return DroneCommand(
                action=CommandAction.ESTOP,
                source=CommandSource.SIGN,
                priority=Priority.ESTOP,
                confidence=confidence,
                ttl_ms=500,
                timestamp_ms=ref_ms,
            )
        if sign == SignLabel.OPEN_PALM:
            return DroneCommand(
                action=CommandAction.HOVER,
                source=CommandSource.SIGN,
                confidence=confidence,
                ttl_ms=500,
                timestamp_ms=ref_ms,
            )
        if sign == SignLabel.FIST:
            return DroneCommand(
                action=CommandAction.LAND,
                source=CommandSource.SIGN,
                confidence=confidence,
                ttl_ms=1000,
                timestamp_ms=ref_ms,
            )
        if sign == SignLabel.THUMBS_UP:
            action = CommandAction.TAIL_COME_CLOSE if self._airborne_hint else CommandAction.TAKEOFF
            return DroneCommand(
                action=action,
                source=CommandSource.SIGN,
                confidence=confidence,
                ttl_ms=1000,
                timestamp_ms=ref_ms,
            )
        if sign == SignLabel.THREE_FINGERS:
            return DroneCommand(
                action=CommandAction.TAIL_MONITOR_RANGE,
                source=CommandSource.SIGN,
                confidence=confidence,
                ttl_ms=1000,
                timestamp_ms=ref_ms,
            )
        if sign == SignLabel.PEACE:
            action = CommandAction.FOLLOW_STOP if self._follow_active_hint else CommandAction.FOLLOW_START
            return DroneCommand(
                action=action,
                source=CommandSource.SIGN,
                params={"target_class": "person"},
                confidence=confidence,
                ttl_ms=800,
                timestamp_ms=ref_ms,
            )

        nudge_map = {
            SignLabel.POINT_LEFT: {"vx": 0.0, "vy": -self.nudge_speed, "vz": 0.0, "yaw_rate": 0.0},
            SignLabel.POINT_RIGHT: {"vx": 0.0, "vy": self.nudge_speed, "vz": 0.0, "yaw_rate": 0.0},
            SignLabel.POINT_UP: {"vx": 0.0, "vy": 0.0, "vz": self.nudge_speed, "yaw_rate": 0.0},
            SignLabel.POINT_DOWN: {"vx": 0.0, "vy": 0.0, "vz": -self.nudge_speed, "yaw_rate": 0.0},
        }
        if sign in nudge_map:
            return DroneCommand(
                action=CommandAction.VELOCITY,
                source=CommandSource.SIGN,
                params=nudge_map[sign],
                confidence=confidence,
                ttl_ms=self.nudge_ttl_ms,
                timestamp_ms=ref_ms,
            )
        return None


class GestureDetector:
    """MediaPipe Hands wrapper (Tasks API or legacy Solutions API) feeding GestureClassifier."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.classifier = GestureClassifier(
            hold_ms=int(cfg.get("hold_ms", 500)),
            estop_hold_ms=int(cfg.get("estop_hold_ms", 250)),
            cooldown_ms=int(cfg.get("cooldown_ms", 1500)),
            nudge_ttl_ms=int(cfg.get("nudge_ttl_ms", 350)),
            ml_model_path=cfg.get("ml_model_path") if cfg.get("use_dl_model", True) else None,
            ml_min_confidence=float(cfg.get("ml_min_confidence", 0.70)),
        )
        self._hands_impl: Any = None
        self._tasks_landmarker: Any = None
        self._mp: Any = None
        self.active_engine = "none"

        if not self.enabled or cfg.get("engine") == "none":
            return

        try:
            import mediapipe as mp  # type: ignore

            self._mp = mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self._hands_impl = mp.solutions.hands.Hands(
                    max_num_hands=2,
                    min_detection_confidence=float(cfg.get("min_detection_confidence", 0.65)),
                    min_tracking_confidence=float(cfg.get("min_tracking_confidence", 0.6)),
                )
                self.active_engine = "mediapipe_solutions"
                return

            if hasattr(mp, "tasks"):
                from pathlib import Path
                from mediapipe.tasks.python import BaseOptions  # type: ignore
                from mediapipe.tasks.python import vision  # type: ignore

                model_path = Path(str(cfg.get("model_path", "models/hand_landmarker.task")))
                if model_path.exists():
                    options = vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(model_path)),
                        running_mode=vision.RunningMode.IMAGE,
                        num_hands=2,
                        min_hand_detection_confidence=float(cfg.get("min_detection_confidence", 0.65)),
                        min_hand_presence_confidence=float(cfg.get("min_detection_confidence", 0.65)),
                        min_tracking_confidence=float(cfg.get("min_tracking_confidence", 0.6)),
                    )
                    self._tasks_landmarker = vision.HandLandmarker.create_from_options(options)
                    self.active_engine = "mediapipe_tasks"
        except Exception:
            self.active_engine = "none"

    def process(
        self,
        frame: np.ndarray,
        follow_active: bool = False,
        airborne: bool = False,
        current_ms: int | None = None,
    ) -> tuple[DroneCommand | None, GestureEvent | None, list[HandObservation]]:
        self.classifier.set_flight_status(airborne=airborne, follow_active=follow_active)
        if self._hands_impl is None and self._tasks_landmarker is None:
            return None, None, []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        observations: list[HandObservation] = []

        if self._tasks_landmarker is not None and self._mp is not None:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._tasks_landmarker.detect(mp_image)
            for idx, lm_set in enumerate(res.hand_landmarks or []):
                pts = [(float(lm.x), float(lm.y)) for lm in lm_set]
                label = "Right"
                conf = 1.0
                if res.handedness and idx < len(res.handedness) and res.handedness[idx]:
                    cls = res.handedness[idx][0]
                    label = str(cls.category_name or "Right")
                    conf = float(cls.score)
                observations.append(HandObservation(landmarks=pts, handedness=label, confidence=conf))
        elif self._hands_impl is not None:
            res = self._hands_impl.process(rgb)
            if res.multi_hand_landmarks:
                handed_list = res.multi_handedness or []
                for idx, lm_set in enumerate(res.multi_hand_landmarks):
                    pts = [(lm.x, lm.y) for lm in lm_set.landmark]
                    label = "Right"
                    conf = 1.0
                    if idx < len(handed_list) and handed_list[idx].classification:
                        cls = handed_list[idx].classification[0]
                        label = str(cls.label)
                        conf = float(cls.score)
                    observations.append(HandObservation(landmarks=pts, handedness=label, confidence=conf))

        cmd, event = self.classifier.update(observations, current_ms=current_ms)
        return cmd, event, observations

    def close(self) -> None:
        if self._tasks_landmarker is not None:
            self._tasks_landmarker.close()
            self._tasks_landmarker = None
        if self._hands_impl is not None:
            self._hands_impl.close()
            self._hands_impl = None
