"""PyTorch Imitation Learning Navigation & Obstacle-Avoidance Policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

NAV_OBS_DIM = 20  # [err_x, err_y, err_dist, target_visible, 16 normalized LiDAR rays]
NAV_ACT_DIM = 4   # [vx, vy, vz, yaw_rate_norm]


def build_nav_policy():
    import torch.nn as nn  # type: ignore

    return nn.Sequential(
        nn.Linear(NAV_OBS_DIM, 128),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, NAV_ACT_DIM),
        nn.Tanh(),
    )


def collect_expert_rollouts(episodes: int = 20, steps_per_ep: int = 160, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Collect (obs, expert_action) pairs from VisualServoController + ObstacleAvoider in SimWorld."""
    from backends.sim_webcam import SimWebcamBackend
    from core.obstacle_avoidance import ObstacleAvoider
    from core.visual_servo import VisualServoController, VisualServoSettings
    from perception.object_detector import SimpleIoUTracker
    from sim_world.world import SimWorld, detect_person_from_fpv

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    dt = 0.05
    max_vx, max_vy, max_vz, max_yaw = 0.85, 0.85, 0.5, 45.0

    for ep in range(episodes):
        world = SimWorld(arena_half_size=6.5, num_obstacles=8, seed=seed + ep)
        backend = SimWebcamBackend()
        backend.connect()
        backend.takeoff(1.2)
        servo = VisualServoController(VisualServoSettings(target_height_ratio=0.44))
        avoider = ObstacleAvoider(max_speed=max_vx)
        tracker = SimpleIoUTracker(iou_threshold=0.25)

        for step in range(steps_per_ep):
            tel = backend.get_telemetry()
            fpv = world.render_drone_fpv(tel.x, tel.y, tel.z, tel.yaw_deg, 320, 240)
            dets = detect_person_from_fpv(fpv, tracker)
            cmd, locked = servo.compute(dets, 320, 240, current_ms=1000 + step * 50)

            vx, vy, vz, yaw_rate = (0.0, 0.0, 0.0, 0.0)
            if cmd is not None and cmd.params:
                vx = float(cmd.params.get("vx", 0.0))
                vy = float(cmd.params.get("vy", 0.0))
                vz = float(cmd.params.get("vz", 0.0))
                yaw_rate = float(cmd.params.get("yaw_rate", 0.0))

            avoid = avoider.filter_velocity(vx, vy, vz, yaw_rate, tel.x, tel.y, tel.z, tel.yaw_deg, world.obstacles)
            if locked is not None:
                cx, cy = locked.center
                err_x = (cx - 160.0) / 160.0
                err_y = (120.0 - cy) / 120.0
                err_dist = 0.44 - (locked.height / 240.0)
                vis = 1.0
            else:
                err_x = err_y = err_dist = vis = 0.0

            ray_norm = [min(d / avoider.max_ray_range, 1.0) for _, d in avoid.ray_distances]
            obs_vec = np.array([err_x, err_y, err_dist, vis, *ray_norm], dtype=np.float32)
            act_vec = np.array(
                [
                    np.clip(avoid.vx / max_vx, -1.0, 1.0),
                    np.clip(avoid.vy / max_vy, -1.0, 1.0),
                    np.clip(avoid.vz / max_vz, -1.0, 1.0),
                    np.clip(avoid.yaw_rate / max_yaw, -1.0, 1.0),
                ],
                dtype=np.float32,
            )
            obs_list.append(obs_vec)
            act_list.append(act_vec)

            backend.set_velocity(avoid.vx, avoid.vy, avoid.vz, avoid.yaw_rate)
            backend.step(dt)
            tel = backend.get_telemetry()
            world.step(dt, tel.x, tel.y, tel.z, tel.armed)
        backend.disconnect()

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


class TorchNavPolicyPredictor:
    """Loads models/nav_policy.pt for neural visual-servoing + obstacle avoidance."""

    def __init__(self, checkpoint_path: str | Path = "models/nav_policy.pt") -> None:
        import torch  # type: ignore

        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        self.model = build_nav_policy()
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.scales = ckpt.get("scales", (0.85, 0.85, 0.5, 45.0))
        self._torch = torch

    def predict(self, obs: np.ndarray) -> tuple[float, float, float, float]:
        with self._torch.no_grad():
            x = self._torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
            out = self.model(x)[0].numpy()
        return (
            float(out[0] * self.scales[0]),
            float(out[1] * self.scales[1]),
            float(out[2] * self.scales[2]),
            float(out[3] * self.scales[3]),
        )
