"""Reactive LiDAR/potential-field obstacle avoidance for drone navigation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence


@dataclass(slots=True)
class ObstacleCircle:
    obs_id: int
    x: float
    y: float
    radius: float
    height: float
    kind: str = "pillar"


@dataclass(slots=True)
class AvoidanceResult:
    vx: float
    vy: float
    vz: float
    yaw_rate: float
    avoidance_active: bool
    min_clearance_m: float
    ray_distances: list[tuple[float, float]] = field(default_factory=list)  # (rel_angle_rad, dist_m)


class ObstacleAvoider:
    """Computes repulsive + tangential avoidance adjustments in drone body frame."""

    def __init__(
        self,
        drone_radius: float = 0.35,
        influence_dist: float = 1.65,
        repel_gain: float = 1.15,
        tangent_gain: float = 0.75,
        max_speed: float = 0.9,
        num_rays: int = 16,
        max_ray_range: float = 4.0,
    ) -> None:
        self.drone_radius = drone_radius
        self.influence_dist = influence_dist
        self.repel_gain = repel_gain
        self.tangent_gain = tangent_gain
        self.max_speed = max_speed
        self.num_rays = num_rays
        self.max_ray_range = max_ray_range

    def compute_rays(
        self,
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw_deg: float,
        obstacles: Sequence[ObstacleCircle],
    ) -> list[tuple[float, float]]:
        """Simulate 2D horizontal LiDAR ray distances at current drone altitude."""
        yaw_rad = math.radians(drone_yaw_deg)
        rays: list[tuple[float, float]] = []
        for i in range(self.num_rays):
            rel_ang = (2.0 * math.pi * i) / self.num_rays
            world_ang = yaw_rad + rel_ang
            dx = math.cos(world_ang)
            dy = math.sin(world_ang)
            best_d = self.max_ray_range

            for obs in obstacles:
                if drone_z > obs.height + 0.35:
                    continue
                # Ray-circle intersection from (drone_x, drone_y) along (dx, dy)
                ocx = obs.x - drone_x
                ocy = obs.y - drone_y
                proj = ocx * dx + ocy * dy
                if proj < 0:
                    continue
                perp_sq = (ocx * ocx + ocy * ocy) - proj * proj
                r_eff = obs.radius + self.drone_radius * 0.4
                if perp_sq <= r_eff * r_eff:
                    hit_d = proj - math.sqrt(max(0.0, r_eff * r_eff - perp_sq))
                    if 0.0 <= hit_d < best_d:
                        best_d = hit_d
            rays.append((rel_ang, best_d))
        return rays

    def filter_velocity(
        self,
        vx: float,
        vy: float,
        vz: float,
        yaw_rate: float,
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw_deg: float,
        obstacles: Sequence[ObstacleCircle],
    ) -> AvoidanceResult:
        yaw_rad = math.radians(drone_yaw_deg)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        # World velocity of desired command
        des_wx = vx * cos_y - vy * sin_y
        des_wy = vx * sin_y + vy * cos_y

        rep_wx = 0.0
        rep_wy = 0.0
        min_clearance = 99.0
        active = False

        for obs in obstacles:
            if drone_z > obs.height + 0.35:
                continue
            dx = drone_x - obs.x
            dy = drone_y - obs.y
            center_dist = math.hypot(dx, dy)
            clearance = center_dist - (obs.radius + self.drone_radius)
            min_clearance = min(min_clearance, clearance)

            if clearance < self.influence_dist:
                active = True
                safe_dist = max(center_dist, 1e-3)
                nx = dx / safe_dist
                ny = dy / safe_dist
                strength = ((self.influence_dist - max(clearance, 0.0)) / self.influence_dist) ** 1.4
                rep_wx += nx * strength * self.repel_gain
                rep_wy += ny * strength * self.repel_gain

                # Tangential slide around obstacle in direction consistent with desired travel
                tx1, ty1 = -ny, nx
                tx2, ty2 = ny, -nx
                dot1 = tx1 * des_wx + ty1 * des_wy
                dot2 = tx2 * des_wx + ty2 * des_wy
                tx, ty = (tx1, ty1) if dot1 >= dot2 else (tx2, ty2)
                rep_wx += tx * strength * self.tangent_gain
                rep_wy += ty * strength * self.tangent_gain

        out_wx = des_wx + rep_wx
        out_wy = des_wy + rep_wy
        speed = math.hypot(out_wx, out_wy)
        if speed > self.max_speed:
            scale = self.max_speed / speed
            out_wx *= scale
            out_wy *= scale

        # Convert back to body frame (vx forward, vy right)
        out_vx = out_wx * cos_y + out_wy * sin_y
        out_vy = -out_wx * sin_y + out_wy * cos_y

        rays = self.compute_rays(drone_x, drone_y, drone_z, drone_yaw_deg, obstacles)
        return AvoidanceResult(
            vx=out_vx,
            vy=out_vy,
            vz=vz,
            yaw_rate=yaw_rate,
            avoidance_active=active,
            min_clearance_m=min_clearance if min_clearance < 90.0 else 9.9,
            ray_distances=rays,
        )
