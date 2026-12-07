"""Tests for the 3D world, FPV CV person detector, obstacle avoidance, and demo simulator."""

from __future__ import annotations

import math

from core.obstacle_avoidance import ObstacleAvoider, ObstacleCircle
from demo_sim import InteractiveSimulator
from main import load_config
from perception.object_detector import SimpleIoUTracker
from sim_world.world import SimWorld, detect_person_from_fpv


def test_random_obstacles_keep_spawn_clear() -> None:
    world = SimWorld(arena_half_size=6.5, num_obstacles=10, seed=123)
    assert len(world.obstacles) == 10
    for obs in world.obstacles:
        assert math.hypot(obs.x, obs.y) >= 1.55
        assert math.hypot(obs.x - world.person.x, obs.y - world.person.y) >= 1.35


def test_fpv_renders_and_detects_person() -> None:
    world = SimWorld(arena_half_size=6.5, num_obstacles=6, seed=7)
    fpv = world.render_drone_fpv(drone_x=0.0, drone_y=0.0, drone_z=1.2, drone_yaw_deg=0.0, width=640, height=520)
    tracker = SimpleIoUTracker()
    dets = detect_person_from_fpv(fpv, tracker)
    assert len(dets) == 1
    assert dets[0].label == "person"
    assert dets[0].track_id == 1


def test_obstacle_avoider_steers_away_from_close_obstacle() -> None:
    avoider = ObstacleAvoider(drone_radius=0.35, influence_dist=1.6)
    obs = [ObstacleCircle(obs_id=1, x=1.0, y=0.0, radius=0.4, height=2.5)]
    res = avoider.filter_velocity(
        vx=0.6,
        vy=0.0,
        vz=0.0,
        yaw_rate=0.0,
        drone_x=0.0,
        drone_y=0.0,
        drone_z=1.2,
        drone_yaw_deg=0.0,
        obstacles=obs,
    )
    assert res.avoidance_active is True
    assert res.vx < 0.6


def test_scripted_demo_simulator_completes_without_collisions() -> None:
    cfg = load_config("config/default.yaml")
    cfg["voice"]["engine"] = "text"
    sim = InteractiveSimulator(cfg=cfg, num_obstacles=8, seed=42, use_webcam_signs=False)
    summary = sim.run(headless=True, max_frames=280, scripted_demo=True)
    assert summary["frames"] == 280
    assert summary["collisions"] == 0
    assert summary["final_state"] == "DISARMED"
    assert summary["trail_points"] > 10
