"""Tests for PyTorch Hand-Sign MLP feature invariance, training, and inference."""

from __future__ import annotations

import random

import numpy as np

from core.commands import CommandAction
from ml.collect_sign_data import synthesize_hand_landmarks
from ml.sign_model import TorchSignPredictor, landmarks_to_features
from ml.train_sign_mlp import train_sign_model
from perception.gesture_detector import GestureClassifier, HandObservation


def test_landmark_features_translation_and_scale_invariant() -> None:
    rng = random.Random(7)
    np_rng = np.random.default_rng(7)
    base = np.asarray(synthesize_hand_landmarks("OPEN_PALM", rng, np_rng), dtype=np.float32)
    shifted_scaled = (base - base[0]) * 1.85 + np.array([0.75, 0.25], dtype=np.float32)

    f1 = landmarks_to_features([(float(x), float(y)) for x, y in base])
    f2 = landmarks_to_features([(float(x), float(y)) for x, y in shifted_scaled])
    assert np.allclose(f1, f2, atol=1e-4)


def test_train_and_use_pytorch_sign_mlp(tmp_path) -> None:
    ckpt = tmp_path / "sign_mlp.pt"
    plot = tmp_path / "train.png"
    metrics = train_sign_model(
        synth_samples_per_class=120,
        epochs=20,
        checkpoint_out=ckpt,
        plot_out=plot,
    )
    assert metrics["test_acc"] >= 0.92
    assert ckpt.exists()
    assert plot.exists()

    predictor = TorchSignPredictor(ckpt)
    rng = random.Random(99)
    np_rng = np.random.default_rng(99)
    pts = synthesize_hand_landmarks("PEACE", rng, np_rng)
    label, conf = predictor.predict(pts)
    assert label == "PEACE"
    assert conf > 0.70

    clf = GestureClassifier(hold_ms=200, cooldown_ms=500, ml_model_path=ckpt)
    assert clf.classifier_mode == "pytorch_mlp"
    hand = HandObservation(landmarks=pts, handedness="Right", confidence=0.95)
    clf.update([hand], current_ms=100)
    cmd, ev = clf.update([hand], current_ms=350)
    assert ev is not None and ev.sign == "PEACE"
    assert cmd is not None and cmd.action == CommandAction.FOLLOW_START
