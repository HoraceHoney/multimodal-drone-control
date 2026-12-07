"""Tests for Eclipse SUMO scenario generation and TraCI drone integration."""

from __future__ import annotations

from main import load_config
from sumo_drone import SumoDroneSimulator
from sumo_sim.scenario_gen import generate_sumo_scenario


def test_generate_sumo_scenario(tmp_path) -> None:
    cfg_path, obstacles, spawn = generate_sumo_scenario(out_dir=tmp_path, num_obstacles=10, seed=7)
    assert cfg_path.exists()
    assert (tmp_path / "city.net.xml").exists()
    assert (tmp_path / "routes.rou.xml").exists()
    assert (tmp_path / "obstacles.add.xml").exists()
    assert len(obstacles) == 10
    assert len(spawn) == 2


def test_sumo_drone_headless_scripted_demo() -> None:
    cfg = load_config("config/default.yaml")
    cfg["voice"]["engine"] = "text"
    sim = SumoDroneSimulator(
        cfg=cfg,
        num_obstacles=10,
        seed=42,
        gui=False,
        use_webcam_signs=False,
        show_fpv_window=False,
    )
    summary = sim.run(max_frames=220, scripted_demo=True)
    assert summary["frames"] == 220
    assert summary["final_state"] == "DISARMED"
