"""Object detection (YOLOv8 or OpenCV HOG fallback) and lightweight IoU tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.commands import Detection


def compute_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


@dataclass
class _Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    label: str
    missed: int = 0
    vx: float = 0.0
    vy: float = 0.0

    def predicted_bbox(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox
        dx = int(round(self.vx * min(self.missed + 1, 6)))
        dy = int(round(self.vy * min(self.missed + 1, 6)))
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def extract_torso_histogram(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """Extract normalized 2D Hue-Saturation histogram from a person's upper-body region."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 10:
        return None
    cx1 = max(0, x1 + int(bw * 0.20))
    cx2 = min(w_img, x2 - int(bw * 0.20))
    cy1 = max(0, y1 + int(bh * 0.20))
    cy2 = min(h_img, y1 + int(bh * 0.62))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    total = float(hist.sum())
    if total > 1e-6:
        hist = hist / total
    return hist.astype(np.float32)


def histogram_similarity(hist_a: np.ndarray | None, hist_b: np.ndarray | None) -> float:
    """Return [0.0, 1.0] histogram intersection similarity."""
    if hist_a is None or hist_b is None:
        return 0.0
    return float(np.minimum(hist_a, hist_b).sum())


class SimpleIoUTracker:
    """Assigns persistent track IDs across frames using predictive IoU matching."""

    def __init__(self, iou_threshold: float = 0.30, max_missed: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: list[_Track] = []

    def update(self, detections: list[Detection]) -> list[Detection]:
        unmatched_tracks = list(self._tracks)
        assigned: list[Detection] = []

        for det in detections:
            if det.track_id is not None:
                assigned.append(det)
                continue

            best_track: _Track | None = None
            best_iou = self.iou_threshold
            for trk in unmatched_tracks:
                if trk.label != det.label:
                    continue
                iou = compute_iou(trk.predicted_bbox(), det.bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_track = trk

            if best_track is not None:
                old_cx = 0.5 * (best_track.bbox[0] + best_track.bbox[2])
                old_cy = 0.5 * (best_track.bbox[1] + best_track.bbox[3])
                new_cx, new_cy = det.center
                best_track.vx = 0.6 * best_track.vx + 0.4 * (new_cx - old_cx)
                best_track.vy = 0.6 * best_track.vy + 0.4 * (new_cy - old_cy)
                best_track.bbox = det.bbox
                best_track.missed = 0
                unmatched_tracks.remove(best_track)
                det.track_id = best_track.track_id
            else:
                new_trk = _Track(track_id=self._next_id, bbox=det.bbox, label=det.label)
                self._next_id += 1
                self._tracks.append(new_trk)
                det.track_id = new_trk.track_id
            assigned.append(det)

        for trk in unmatched_tracks:
            trk.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]
        return assigned


class ObjectDetector:
    """Multi-backend object detector supporting YOLOv8 and OpenCV HOG person fallback."""

    def __init__(
        self,
        engine: str = "auto",
        model_path: str = "yolov8n.pt",
        target_classes: list[str] | None = None,
        min_confidence: float = 0.45,
        iou_match_threshold: float = 0.35,
    ) -> None:
        self.target_classes = set(target_classes or ["person"])
        self.min_confidence = min_confidence
        self.tracker = SimpleIoUTracker(iou_threshold=iou_match_threshold)
        self._yolo: Any = None
        self._hog: Any = None
        self.active_engine = "none"
        self._init_engine(engine, model_path)

    def _init_engine(self, engine: str, model_path: str) -> None:
        if engine == "none":
            self.active_engine = "none"
            return

        if engine in {"auto", "yolo"}:
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo = YOLO(model_path)
                self.active_engine = "yolo"
                return
            except Exception:
                if engine == "yolo":
                    raise

        if engine in {"auto", "opencv_hog"}:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self._hog = hog
            self.active_engine = "opencv_hog"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.active_engine == "none":
            return []

        raw: list[Detection] = []
        if self.active_engine == "yolo" and self._yolo is not None:
            results = self._yolo.predict(
                frame,
                verbose=False,
                conf=self.min_confidence,
            )
            for r in results:
                names = r.names
                boxes = r.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    cls_idx = int(box.cls[0])
                    label = str(names.get(cls_idx, cls_idx))
                    if self.target_classes and label not in self.target_classes:
                        continue
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                    raw.append(Detection(bbox=(x1, y1, x2, y2), label=label, confidence=conf))

        elif self.active_engine == "opencv_hog" and self._hog is not None:
            if not self.target_classes or "person" in self.target_classes:
                h, w = frame.shape[:2]
                scale = 1.0
                proc = frame
                if w > 640:
                    scale = 640.0 / w
                    proc = cv2.resize(frame, (640, int(h * scale)))
                rects, weights = self._hog.detectMultiScale(
                    proc,
                    winStride=(8, 8),
                    padding=(8, 8),
                    scale=1.05,
                )
                for (x, y, rw, rh), weight in zip(rects, weights):
                    conf = min(0.99, float(weight) * 0.5)
                    if conf < self.min_confidence:
                        continue
                    inv = 1.0 / scale
                    raw.append(
                        Detection(
                            bbox=(int(x * inv), int(y * inv), int((x + rw) * inv), int((y + rh) * inv)),
                            label="person",
                            confidence=conf,
                        )
                    )

        return self.tracker.update(raw)
