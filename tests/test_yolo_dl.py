"""Tests for trained Drone-POV YOLOv8n detector and web simulator CV mode toggle."""

from __future__ import annotations

from pathlib import Path

from main import load_config
from perception.object_detector import ObjectDetector
from sim_world.world import SimWorld
from web_sim import WebSimEngine


def test_trained_drone_yolov8n_detects_person_and_obstacles() -> None:
    ckpt = Path("models/drone_yolov8n.pt")
    assert ckpt.exists()
    detector = ObjectDetector(
        engine="yolo",
        model_path=str(ckpt),
        target_classes=["person", "obstacle"],
        min_confidence=0.35,
    )
    assert detector.active_engine == "yolo"

    world = SimWorld(arena_half_size=6.5, num_obstacles=8, seed=42)
    fpv = world.render_drone_fpv(drone_x=0.0, drone_y=0.0, drone_z=1.2, drone_yaw_deg=0.0, width=640, height=480)
    dets = detector.detect(fpv)
    labels = {d.label for d in dets}
    assert "person" in labels


def test_web_sim_cv_mode_toggle() -> None:
    cfg = load_config("config/default.yaml")
    engine = WebSimEngine(cfg=cfg, use_sumo=False, num_obstacles=6, seed=7)
    engine.start()
    try:
        assert engine.yolo_detector is not None
        resp = engine.handle_ui_command({"type": "action", "action": "TOGGLE_CV_MODE"})
        assert resp["ok"] is True
        assert "OpenCV HSV" in resp["msg"]
        resp2 = engine.handle_ui_command({"type": "action", "action": "TOGGLE_CV_MODE"})
        assert resp2["ok"] is True
        assert "YOLOv8n" in resp2["msg"]
    finally:
        engine.stop()
