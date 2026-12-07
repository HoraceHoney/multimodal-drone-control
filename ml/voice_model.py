"""PyTorch Voice Intent MLP classifier with word + character n-gram hashing features."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np

INTENT_CLASSES: tuple[str, ...] = (
    "NONE",
    "ESTOP",
    "TAKEOFF",
    "LAND",
    "HOVER",
    "FOLLOW_START",
    "FOLLOW_STOP",
    "TAIL_COME_CLOSE",
    "TAIL_MONITOR_RANGE",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "MOVE_FORWARD",
    "MOVE_BACK",
    "MOVE_UP",
    "MOVE_DOWN",
    "TURN_LEFT",
    "TURN_RIGHT",
    "CONFIRM",
    "CANCEL",
)

VOICE_FEATURE_DIM = 1024


def _stable_hash_idx(token: str, dim: int = VOICE_FEATURE_DIM) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % dim


def text_to_features(text: str, dim: int = VOICE_FEATURE_DIM) -> np.ndarray:
    """Encode cleaned utterance using hashed word 1-2 grams + char 3-4 grams (L2-normalized)."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    vec = np.zeros(dim, dtype=np.float32)
    if not cleaned:
        return vec

    words = cleaned.split(" ")
    tokens: list[str] = []
    for i, w in enumerate(words):
        tokens.append(f"w1:{w}")
        if i + 1 < len(words):
            tokens.append(f"w2:{w}_{words[i + 1]}")
        padded = f"^{w}$"
        for n in (3, 4):
            if len(padded) >= n:
                for j in range(len(padded) - n + 1):
                    tokens.append(f"c{n}:{padded[j : j + n]}")

    for tok in tokens:
        vec[_stable_hash_idx(tok, dim)] += 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def build_voice_mlp(num_classes: int = len(INTENT_CLASSES)):
    import torch.nn as nn  # type: ignore

    return nn.Sequential(
        nn.Linear(VOICE_FEATURE_DIM, 192),
        nn.BatchNorm1d(192),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(192, 96),
        nn.BatchNorm1d(96),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(96, num_classes),
    )


class TorchVoiceIntentPredictor:
    """Loads models/voice_intent_mlp.pt for fast CPU voice-intent classification."""

    def __init__(self, checkpoint_path: str | Path = "models/voice_intent_mlp.pt") -> None:
        import torch  # type: ignore

        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        self.classes: tuple[str, ...] = tuple(ckpt["classes"])
        self.feature_dim = int(ckpt.get("feature_dim", VOICE_FEATURE_DIM))
        self.model = build_voice_mlp(num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self._torch = torch

    def predict(self, text: str) -> tuple[str, float]:
        feats = text_to_features(text, dim=self.feature_dim)
        if float(np.linalg.norm(feats)) < 1e-6:
            return "NONE", 1.0
        with self._torch.no_grad():
            x = self._torch.from_numpy(feats).unsqueeze(0)
            logits = self.model(x)
            probs = self._torch.softmax(logits, dim=-1)[0]
            conf, idx = self._torch.max(probs, dim=0)
            return self.classes[int(idx)], float(conf)
