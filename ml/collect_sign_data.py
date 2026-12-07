"""Synthetic 21-point hand landmark generator and optional webcam CSV recorder."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random

import numpy as np

from ml.sign_model import SIGN_CLASSES


def _rotate_2d(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return pts @ rot.T


def synthesize_hand_landmarks(
    sign: str,
    rng: random.Random,
    np_rng: np.random.Generator,
    noise_std: float = 0.022,
    canonical: bool = False,
) -> list[tuple[float, float]]:
    """Generate an articulated 21-point hand sample with natural pose, scale, and noise."""
    pts = np.zeros((21, 2), dtype=np.float32)
    # Canonical palm in wrist-centered coordinates (negative y = upward in image space)
    pts[0] = (0.0, 0.0)  # wrist
    pts[1] = (-0.28, -0.20)
    pts[2] = (-0.42, -0.45)
    pts[3] = (-0.48, -0.68)
    pts[4] = (-0.50, -0.88)

    # MCPs for index(5), middle(9), ring(13), pinky(17)
    mcps = [(5, -0.32, -0.92), (9, -0.05, -1.00), (13, 0.22, -0.94), (17, 0.45, -0.80)]
    for idx, mx, my in mcps:
        pts[idx] = (mx + rng.uniform(-0.04, 0.04), my + rng.uniform(-0.04, 0.04))

    def _set_finger(mcp: int, pip: int, dip: int, tip: int, extended: bool, curl: float = 0.0) -> None:
        bx, by = pts[mcp]
        splay = (mcp - 11) * rng.uniform(0.015, 0.035) if extended else 0.0
        if extended:
            seg = rng.uniform(0.28, 0.36)
            pts[pip] = (bx + splay * 0.5, by - seg)
            pts[dip] = (bx + splay * 0.8, by - seg * 1.9)
            pts[tip] = (bx + splay, by - seg * 2.75)
        else:
            fold_y = rng.uniform(0.22, 0.48) + curl * 0.1
            pts[pip] = (bx + rng.uniform(-0.03, 0.03), by - rng.uniform(0.14, 0.24))
            pts[dip] = (bx + rng.uniform(-0.04, 0.04), by + fold_y * 0.5)
            pts[tip] = (bx + rng.uniform(-0.05, 0.05), by + fold_y)

    if sign == "OPEN_PALM":
        for m, p, d, t in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            _set_finger(m, p, d, t, True)
        pts[4] = (-0.68 + rng.uniform(-0.08, 0.06), -0.80 + rng.uniform(-0.08, 0.08))
        rot_deg = rng.uniform(-22.0, 22.0)

    elif sign == "FIST":
        for m, p, d, t in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            _set_finger(m, p, d, t, False)
        pts[2] = (-0.30, -0.52)
        pts[3] = (-0.12, -0.56)
        pts[4] = (0.06 + rng.uniform(-0.06, 0.08), -0.54 + rng.uniform(-0.06, 0.08))
        rot_deg = rng.uniform(-25.0, 25.0)

    elif sign == "PEACE":
        _set_finger(5, 6, 7, 8, True)
        _set_finger(9, 10, 11, 12, True)
        _set_finger(13, 14, 15, 16, False)
        _set_finger(17, 18, 19, 20, False)
        pts[8] += np.array([-0.14, 0.0], dtype=np.float32)
        pts[12] += np.array([0.14, 0.0], dtype=np.float32)
        pts[4] = (0.05, -0.55)
        rot_deg = rng.uniform(-22.0, 22.0)

    elif sign == "THUMBS_UP":
        for m, p, d, t in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            _set_finger(m, p, d, t, False)
        pts[2] = (-0.36, -0.58)
        pts[3] = (-0.38, -0.95)
        pts[4] = (-0.38 + rng.uniform(-0.08, 0.08), -1.35 + rng.uniform(-0.12, 0.08))
        rot_deg = rng.uniform(-18.0, 18.0)

    elif sign == "THREE_FINGERS":
        _set_finger(5, 6, 7, 8, True)
        _set_finger(9, 10, 11, 12, True)
        _set_finger(13, 14, 15, 16, True)
        _set_finger(17, 18, 19, 20, False)
        pts[4] = (0.12, -0.52)
        rot_deg = rng.uniform(-20.0, 20.0)

    elif sign in {"POINT_UP", "POINT_DOWN", "POINT_LEFT", "POINT_RIGHT"}:
        _set_finger(5, 6, 7, 8, True)
        _set_finger(9, 10, 11, 12, False)
        _set_finger(13, 14, 15, 16, False)
        _set_finger(17, 18, 19, 20, False)
        pts[4] = (-0.05, -0.58)
        base_rot = {"POINT_UP": 0.0, "POINT_RIGHT": 90.0, "POINT_DOWN": 180.0, "POINT_LEFT": -90.0}[sign]
        rot_deg = base_rot if canonical else (base_rot + rng.uniform(-24.0, 24.0))

    else:
        # "NONE" hard negatives: pinky only, ring+middle, thumb+pinky (distinct from THREE_FINGERS!)
        variant = rng.choice(["pinky", "ring_middle", "hang_loose", "middle_only"])
        if variant == "pinky":
            flags = (False, False, False, True)
        elif variant == "ring_middle":
            flags = (False, True, True, False)
        elif variant == "middle_only":
            flags = (False, True, False, False)
        else:
            flags = (False, False, True, True)
        for (m, p, d, t), ext in zip(((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)), flags):
            _set_finger(m, p, d, t, ext, curl=0.5)
        pts[4] = (-0.25, -0.60)
        rot_deg = rng.uniform(-30.0, 30.0)

    # Mirror horizontally for handedness invariance (except POINT_LEFT / POINT_RIGHT)
    if not canonical and sign not in {"POINT_LEFT", "POINT_RIGHT"} and rng.random() < 0.5:
        pts[:, 0] *= -1.0

    # Rotate & apply subtle aspect distortion + Gaussian jitter
    if canonical and not sign.startswith("POINT_"):
        rot_deg = 0.0
    pts = _rotate_2d(pts, math.radians(rot_deg))
    if not canonical:
        pts[:, 0] *= rng.uniform(0.85, 1.15)
        pts[:, 1] *= rng.uniform(0.85, 1.15)
    if noise_std > 0:
        pts += np_rng.normal(0.0, noise_std, size=pts.shape).astype(np.float32)

    # Place anywhere in [0.15, 0.85] frame at varying hand sizes
    scale = 0.16 if canonical else rng.uniform(0.09, 0.24)
    offset = np.array([0.5, 0.7] if canonical else [rng.uniform(0.22, 0.78), rng.uniform(0.25, 0.78)], dtype=np.float32)
    world_pts = pts * scale + offset
    return [(float(x), float(y)) for x, y in world_pts]


def generate_synthetic_csv(
    out_csv: str | Path = "data/sign_landmarks_synth.csv",
    samples_per_class: int = 500,
    seed: int = 42,
) -> Path:
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y")]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for label in SIGN_CLASSES:
            for _ in range(samples_per_class):
                pts = synthesize_hand_landmarks(label, rng, np_rng)
                row = [label] + [f"{coord:.6f}" for xy in pts for coord in xy]
                writer.writerow(row)
    return out_path


def record_webcam_samples(out_csv: str | Path = "data/sign_landmarks_webcam.csv") -> None:
    """Interactive webcam collector: press 0-8 to record landmarks for each class."""
    import cv2
    from perception.gesture_detector import GestureDetector
    from ui.hud import HAND_CONNECTIONS

    detector = GestureDetector({"enabled": True})
    if detector.active_engine == "none":
        raise RuntimeError("MediaPipe HandLandmarker not available.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y")]
    counts = {c: 0 for c in SIGN_CLASSES}

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)

        print("Press 0-8 while holding a sign to save frame, [Q] to finish:")
        for idx, cls_name in enumerate(SIGN_CLASSES):
            print(f"  [{idx}] {cls_name}")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                _, _, hands = detector.process(frame)
                h, w = frame.shape[:2]
                for hand in hands:
                    pts = [(int(x * w), int(y * h)) for x, y in hand.landmarks]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (255, 200, 60), 2)
                cv2.putText(frame, "Hold sign & press 0-8 to record | Q=quit", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 240, 255), 2)
                cv2.imshow("Record Hand Sign Dataset", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if ord("0") <= key <= ord("8") and hands:
                    cls_name = SIGN_CLASSES[key - ord("0")]
                    row = [cls_name] + [f"{c:.6f}" for xy in hands[0].landmarks for c in xy]
                    writer.writerow(row)
                    counts[cls_name] += 1
                    print(f"Saved {cls_name} (total={counts[cls_name]})")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            detector.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic or webcam hand-sign landmark dataset")
    parser.add_argument("--record-webcam", action="store_true", help="Record real samples from webcam")
    parser.add_argument("--samples-per-class", type=int, default=500)
    args = parser.parse_args()
    if args.record_webcam:
        record_webcam_samples()
    else:
        p = generate_synthetic_csv(samples_per_class=args.samples_per_class)
        print(f"Generated dataset: {p}")
