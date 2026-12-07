"""PyTorch Hand-Sign MLP model and translation/scale-invariant landmark feature extractor."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np

SIGN_CLASSES: tuple[str, ...] = (
    "NONE",
    "OPEN_PALM",
    "FIST",
    "PEACE",
    "THUMBS_UP",
    "THREE_FINGERS",
    "POINT_LEFT",
    "POINT_RIGHT",
    "POINT_UP",
    "POINT_DOWN",
)

FEATURE_DIM = 48


def landmarks_to_features(landmarks: Sequence[tuple[float, float]]) -> np.ndarray:
    """Convert 21 (x, y) hand landmarks into a 48-D translation & scale-invariant feature vector.

    Preserves global orientation so directional pointing (left/right/up/down) remains separable.
    """
    if len(landmarks) < 21:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    pts = np.asarray(landmarks[:21], dtype=np.float32)
    wrist = pts[0]
    rel = pts - wrist  # translation invariant (21, 2)
    palm_scale = float(np.linalg.norm(rel[9]))
    if palm_scale < 1e-4:
        palm_scale = float(np.max(np.linalg.norm(rel, axis=1)))
    palm_scale = max(palm_scale, 1e-4)

    norm_pts = rel / palm_scale  # (21, 2) -> 42 floats
    flat_xy = norm_pts.reshape(-1)  # 42

    # Tip-to-wrist vs PIP-to-wrist ratios for index, middle, ring, pinky (4 floats)
    ratios = []
    for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip_d = float(np.linalg.norm(norm_pts[tip_idx]))
        pip_d = max(float(np.linalg.norm(norm_pts[pip_idx])), 1e-4)
        ratios.append(tip_d / pip_d)

    # Index pointing vector & thumb upward vector (2 floats: dx_idx, dy_thumb)
    idx_vec = norm_pts[8] - norm_pts[5]
    thumb_dy = float(norm_pts[2][1] - norm_pts[4][1])  # positive when thumb points up

    extra = np.array([*ratios, float(idx_vec[0]), thumb_dy], dtype=np.float32)
    return np.concatenate([flat_xy, extra]).astype(np.float32)


def build_sign_mlp(num_classes: int = len(SIGN_CLASSES)):
    import torch.nn as nn  # type: ignore

    return nn.Sequential(
        nn.Linear(FEATURE_DIM, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(64, num_classes),
    )


class TorchSignPredictor:
    """Loads a trained PyTorch SignMLP checkpoint for fast CPU inference."""

    def __init__(self, checkpoint_path: str | Path = "models/sign_mlp.pt") -> None:
        import torch  # type: ignore

        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        self.classes: tuple[str, ...] = tuple(ckpt["classes"])
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["std"], dtype=np.float32)
        self.model = build_sign_mlp(num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self._torch = torch

    def predict(self, landmarks: Sequence[tuple[float, float]]) -> tuple[str, float]:
        feats = landmarks_to_features(landmarks)
        norm = (feats - self.mean) / np.maximum(self.std, 1e-5)
        with self._torch.no_grad():
            x = self._torch.from_numpy(norm).unsqueeze(0)
            logits = self.model(x)
            probs = self._torch.softmax(logits, dim=-1)[0]
            conf, idx = self._torch.max(probs, dim=0)
            return self.classes[int(idx)], float(conf)
