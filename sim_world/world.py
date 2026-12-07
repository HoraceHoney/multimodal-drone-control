"""3D world simulation with walking person, random obstacles, and FPV image rendering."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import cv2
import numpy as np

from core.commands import Detection
from core.obstacle_avoidance import ObstacleCircle
from perception.object_detector import SimpleIoUTracker


@dataclass(slots=True)
class PersonActor:
    x: float = 2.6
    y: float = 0.2
    z: float = 0.0
    height: float = 1.72
    radius: float = 0.32
    speed: float = 0.65
    heading_rad: float = 0.0
    paused: bool = False
    walk_phase: float = 0.0


def detect_person_from_fpv(
    fpv_frame: np.ndarray,
    tracker: SimpleIoUTracker,
) -> list[Detection]:
    """Run real OpenCV HSV color + contour detection on the rendered drone FPV pixels."""
    hsv = cv2.cvtColor(fpv_frame, cv2.COLOR_BGR2HSV)
    # Person wears bright orange/amber safety vest (Hue ~ 8..24 in OpenCV HSV)
    mask = cv2.inRange(hsv, np.array([6, 135, 110]), np.array([24, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[Detection] = []
    h_img, w_img = fpv_frame.shape[:2]

    if contours:
        best = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(best)
        if area >= 120:
            x, y, bw, bh = cv2.boundingRect(best)
            # Expand torso vest bbox to full person silhouette (head above, legs below)
            x1 = max(0, x - int(bw * 0.25))
            x2 = min(w_img - 1, x + bw + int(bw * 0.25))
            y1 = max(0, y - int(bh * 0.55))
            y2 = min(h_img - 1, y + int(bh * 2.2))
            conf = min(0.98, 0.65 + min(area / 4500.0, 0.33))
            detections.append(Detection(bbox=(x1, y1, x2, y2), label="person", confidence=conf))

    return tracker.update(detections)


class SimWorld:
    """Arena containing obstacles, a walking person, and 3D FPV projection."""

    def __init__(
        self,
        arena_half_size: float = 6.5,
        num_obstacles: int = 8,
        seed: int | None = None,
    ) -> None:
        self.arena_half_size = arena_half_size
        self.num_obstacles = num_obstacles
        self._rng = random.Random(seed)
        self.obstacles: list[ObstacleCircle] = []
        self.person = PersonActor()
        self.drone_trail: list[tuple[float, float, float]] = []
        self.collision_count: int = 0
        self._in_collision = False
        self._target_wp: tuple[float, float] = (3.5, 2.2)
        self.generate_random_obstacles(num_obstacles, seed=seed)

    def generate_random_obstacles(self, count: int | None = None, seed: int | None = None) -> None:
        """Spawn random pillars, crates, and trees away from drone spawn and person."""
        if seed is not None:
            self._rng.seed(seed)
        n = self.num_obstacles if count is None else count
        kinds = ("pillar", "crate", "tree")
        generated: list[ObstacleCircle] = []
        margin = self.arena_half_size - 1.0

        attempts = 0
        while len(generated) < n and attempts < n * 40:
            attempts += 1
            ox = self._rng.uniform(-margin, margin)
            oy = self._rng.uniform(-margin, margin)
            radius = self._rng.uniform(0.35, 0.62)
            height = self._rng.uniform(1.6, 3.2)

            # Keep drone start (0,0) and person clear
            if math.hypot(ox, oy) < 1.55:
                continue
            if math.hypot(ox - self.person.x, oy - self.person.y) < 1.35:
                continue
            if any(math.hypot(ox - g.x, oy - g.y) < (radius + g.radius + 0.95) for g in generated):
                continue

            generated.append(
                ObstacleCircle(
                    obs_id=len(generated) + 1,
                    x=ox,
                    y=oy,
                    radius=radius,
                    height=height,
                    kind=self._rng.choice(kinds),
                )
            )

        self.obstacles = generated
        self._pick_new_person_waypoint()

    def _pick_new_person_waypoint(self) -> None:
        limit = self.arena_half_size - 1.1
        for _ in range(40):
            wx = self._rng.uniform(-limit, limit)
            wy = self._rng.uniform(-limit, limit)
            if all(math.hypot(wx - o.x, wy - o.y) > (o.radius + 0.9) for o in self.obstacles):
                self._target_wp = (wx, wy)
                return
        self._target_wp = (2.8, 0.0)

    def reset_stats(self) -> None:
        self.drone_trail.clear()
        self.collision_count = 0
        self._in_collision = False

    def step(self, dt: float, drone_x: float, drone_y: float, drone_z: float, drone_armed: bool) -> None:
        dt = max(0.0, min(dt, 0.15))

        # Record trail while flying
        if drone_armed:
            if not self.drone_trail or math.hypot(drone_x - self.drone_trail[-1][0], drone_y - self.drone_trail[-1][1]) > 0.08:
                self.drone_trail.append((drone_x, drone_y, drone_z))
                if len(self.drone_trail) > 350:
                    self.drone_trail.pop(0)

        # Check obstacle collisions
        colliding = False
        if drone_armed:
            for obs in self.obstacles:
                if drone_z <= obs.height + 0.15:
                    if math.hypot(drone_x - obs.x, drone_y - obs.y) < (obs.radius + 0.28):
                        colliding = True
                        break
        if colliding and not self._in_collision:
            self.collision_count += 1
        self._in_collision = colliding

        # Move person smoothly around obstacles
        if self.person.paused:
            return

        tx, ty = self._target_wp
        dx = tx - self.person.x
        dy = ty - self.person.y
        dist = math.hypot(dx, dy)
        if dist < 0.45:
            self._pick_new_person_waypoint()
            return

        vx = (dx / dist) * self.person.speed
        vy = (dy / dist) * self.person.speed

        # Person obstacle avoidance steering
        for obs in self.obstacles:
            ox = self.person.x - obs.x
            oy = self.person.y - obs.y
            od = math.hypot(ox, oy)
            safe = obs.radius + self.person.radius + 0.55
            if od < safe and od > 1e-3:
                push = (safe - od) / safe * 1.4
                vx += (ox / od) * push
                vy += (oy / od) * push

        spd = math.hypot(vx, vy)
        if spd > 1e-3:
            vx = (vx / spd) * self.person.speed
            vy = (vy / spd) * self.person.speed
            self.person.heading_rad = math.atan2(vy, vx)

        self.person.x = max(-self.arena_half_size + 0.5, min(self.arena_half_size - 0.5, self.person.x + vx * dt))
        self.person.y = max(-self.arena_half_size + 0.5, min(self.arena_half_size - 0.5, self.person.y + vy * dt))
        self.person.walk_phase += dt * 7.5

    def _project_point(
        self,
        wx: float,
        wy: float,
        wz: float,
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw_deg: float,
        width: int,
        height: int,
        focal_px: float = 470.0,
        camera_pitch_deg: float = 0.0,
    ) -> tuple[int, int, float] | None:
        """Project world point into drone forward camera (+X forward, +Y right, +Z up)."""
        yaw = math.radians(drone_yaw_deg)
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)

        dx = wx - drone_x
        dy = wy - drone_y
        dz = wz - drone_z

        # Body camera axes: cam_depth = forward, cam_right = right, cam_up = up
        cam_depth = dx * cos_y + dy * sin_y
        cam_right = -dx * sin_y + dy * cos_y
        cam_up = dz

        if camera_pitch_deg != 0.0:
            p_rad = math.radians(camera_pitch_deg)
            cp, sp = math.cos(p_rad), math.sin(p_rad)
            cam_depth, cam_up = cam_depth * cp - cam_up * sp, cam_up * cp + cam_depth * sp

        if cam_depth <= 0.25:
            return None

        u = int(width * 0.5 + (cam_right / cam_depth) * focal_px)
        v = int(height * 0.5 - (cam_up / cam_depth) * focal_px)
        return u, v, cam_depth

    def render_drone_fpv(
        self,
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw_deg: float,
        width: int = 640,
        height: int = 540,
        randomize_rng: random.Random | None = None,
        extra_pedestrians: list[tuple[float, float, float]] | None = None,
        extra_vehicles: list[dict[str, float | str]] | None = None,
        roads: list[list[tuple[float, float]]] | None = None,
        weather: str = "day",
        camera_pitch_deg: float = 0.0,
    ) -> np.ndarray:
        """Render synthetic 3D perspective camera feed from the drone's onboard camera."""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        focal_px = 470.0
        horizon_y = max(20, min(height - 20, int(height // 2 - math.tan(math.radians(camera_pitch_deg)) * focal_px)))

        if randomize_rng is not None:
            sky_col = random.Random(randomize_rng.randint(0, 10**9)).choice(
                [(195, 145, 95), (165, 165, 165), (95, 70, 55), (210, 185, 155), (58, 42, 30)]
            )
            gnd_col = randomize_rng.choice(
                [(48, 72, 46), (62, 62, 66), (78, 86, 94), (52, 64, 74), (36, 46, 38)]
            )
            grid_col = tuple(max(0, min(255, c + randomize_rng.randint(-18, 22))) for c in gnd_col)
            frame[:horizon_y, :] = sky_col
            frame[horizon_y:, :] = gnd_col
            noise_patch = np.random.default_rng(randomize_rng.randint(0, 10**6)).integers(
                -14, 15, size=(height - horizon_y, width, 3), dtype=np.int16
            )
            gnd_slice = frame[horizon_y:, :].astype(np.int16) + noise_patch
            frame[horizon_y:, :] = np.clip(gnd_slice, 0, 255).astype(np.uint8)
        else:
            if weather == "dusk":
                sky_top, sky_bot = (32, 22, 38), (95, 65, 85)
                gnd_col, grid_col = (30, 34, 38), (44, 48, 54)
            elif weather == "fog":
                sky_top, sky_bot = (135, 145, 152), (165, 172, 178)
                gnd_col, grid_col = (68, 76, 72), (82, 92, 86)
            else:
                sky_top, sky_bot = (135, 92, 52), (185, 148, 108)
                gnd_col, grid_col = (44, 56, 44), (58, 72, 58)

            # Vertical sky gradient
            for row in range(horizon_y):
                t = row / max(horizon_y - 1, 1)
                frame[row, :] = tuple(int(sky_top[c] * (1 - t) + sky_bot[c] * t) for c in range(3))
            frame[horizon_y:, :] = gnd_col

            # Distant skyline silhouette along the horizon
            sky_shift = int((drone_yaw_deg / 360.0) * width * 2)
            sil_col = (42, 46, 56) if weather != "fog" else (120, 128, 136)
            for idx in range(28):
                bx = (idx * 52 - sky_shift) % (width + 80) - 40
                bh = 16 + ((idx * 37) % 44)
                bw = 26 + ((idx * 19) % 24)
                cv2.rectangle(frame, (bx, horizon_y - bh), (bx + bw, horizon_y), sil_col, -1)

        # Perspective SUMO roads on the ground plane
        def _proj(wx: float, wy: float, wz: float) -> tuple[int, int, float] | None:
            return self._project_point(
                wx, wy, wz, drone_x, drone_y, drone_z, drone_yaw_deg, width, height, focal_px, camera_pitch_deg
            )

        if roads:
            for road_pts in roads:
                for k in range(len(road_pts) - 1):
                    r1x, r1y = road_pts[k]
                    r2x, r2y = road_pts[k + 1]
                    steps_sub = 4
                    for s_i in range(steps_sub):
                        t0, t1 = s_i / steps_sub, (s_i + 1) / steps_sub
                        p1 = _proj(r1x + (r2x - r1x) * t0, r1y + (r2y - r1y) * t0, 0.01)
                        p2 = _proj(r1x + (r2x - r1x) * t1, r1y + (r2y - r1y) * t1, 0.01)
                        if p1 and p2:
                            road_w = max(4, int(1100.0 / max(0.5 * (p1[2] + p2[2]), 1.5)))
                            cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (52, 56, 62), min(72, road_w))
                            if s_i % 2 == 0:
                                cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (140, 175, 195), 1)
        else:
            gx0 = int(round(drone_x))
            gy0 = int(round(drone_y))
            span = 10
            for gx in range(gx0 - span, gx0 + span + 1):
                p1 = _proj(gx, gy0 - span, 0.0)
                p2 = _proj(gx, gy0 + span, 0.0)
                if p1 and p2:
                    cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), grid_col, 1)
            for gy in range(gy0 - span, gy0 + span + 1):
                q1 = _proj(gx0 - span, gy, 0.0)
                q2 = _proj(gx0 + span, gy, 0.0)
                if q1 and q2:
                    cv2.line(frame, (q1[0], q1[1]), (q2[0], q2[1]), grid_col, 1)

        # Depth-sort obstacles + vehicles + pedestrians back-to-front (painter's algorithm)
        drawables: list[tuple[float, str, object]] = []
        for obs in self.obstacles:
            d = math.hypot(obs.x - drone_x, obs.y - drone_y)
            if d < 42.0:
                drawables.append((d, "obs", obs))
        for veh in (extra_vehicles or []):
            vd = math.hypot(float(veh["x"]) - drone_x, float(veh["y"]) - drone_y)
            if vd < 40.0:
                drawables.append((vd, "veh", veh))
        for p_idx, ep in enumerate(extra_pedestrians or []):
            epd = math.hypot(ep[0] - drone_x, ep[1] - drone_y)
            if epd < 36.0:
                drawables.append((epd, "ped", (p_idx, ep)))
        p_dist = math.hypot(self.person.x - drone_x, self.person.y - drone_y)
        drawables.append((p_dist, "person", self.person))
        drawables.sort(key=lambda item: -item[0])

        for _, kind, obj in drawables:
            if kind == "obs":
                obs: ObstacleCircle = obj  # type: ignore[assignment]
                base = _proj(obs.x, obs.y, 0.0)
                top = _proj(obs.x, obs.y, obs.height)
                if base is None or top is None:
                    continue
                bu, bv, depth = base
                tu, tv, _ = top
                half_w = max(4, int((obs.radius / depth) * focal_px))
                if bu + half_w < 0 or bu - half_w > width:
                    continue

                if obs.kind == "building":
                    b_col = (72, 82, 98) if weather != "dusk" else (48, 52, 68)
                    side_col = (54, 62, 76)
                    side_w = max(4, int(half_w * 0.35))
                    cv2.rectangle(frame, (bu - half_w, tv), (bu + half_w, bv), b_col, -1)
                    cv2.rectangle(frame, (bu + half_w, tv + 4), (bu + half_w + side_w, bv), side_col, -1)
                    cv2.rectangle(frame, (bu - half_w, tv), (bu + half_w, bv), (125, 140, 165), 1)
                    # Lit windows grid
                    if half_w >= 14 and (bv - tv) >= 24:
                        win_col = (180, 215, 240) if weather != "dusk" else (110, 215, 255)
                        cols = max(2, min(5, half_w // 8))
                        rows = max(2, min(7, (bv - tv) // 14))
                        for r_i in range(rows):
                            wy = tv + 6 + int(r_i * (bv - tv - 10) / rows)
                            for c_i in range(cols):
                                wx = bu - half_w + 5 + int(c_i * (2 * half_w - 8) / cols)
                                cv2.rectangle(frame, (wx, wy), (wx + max(3, half_w // 4), wy + 5), win_col, -1)
                elif obs.kind == "tree":
                    trunk_w = max(3, half_w // 3)
                    mid_v = int(bv - (bv - tv) * 0.45)
                    trunk_col = (randomize_rng.randint(30, 65), randomize_rng.randint(50, 85), randomize_rng.randint(75, 115)) if randomize_rng else (42, 62, 92)
                    leaf_col = (randomize_rng.randint(30, 75), randomize_rng.randint(95, 165), randomize_rng.randint(35, 85)) if randomize_rng else (45, 130, 55)
                    cv2.ellipse(frame, (bu, bv), (max(5, half_w), max(2, half_w // 4)), 0, 0, 360, (24, 30, 24), -1)
                    cv2.rectangle(frame, (bu - trunk_w, mid_v), (bu + trunk_w, bv), trunk_col, -1)
                    cv2.circle(frame, (bu, int((tv + mid_v) * 0.5)), max(8, int(half_w * 1.15)), leaf_col, -1)
                    cv2.circle(frame, (bu - max(2, half_w // 4), int((tv + mid_v) * 0.45)), max(6, int(half_w * 0.75)), tuple(min(255, c + 25) for c in leaf_col), -1)
                elif obs.kind == "crate":
                    crate_col = (randomize_rng.randint(45, 115), randomize_rng.randint(75, 145), randomize_rng.randint(105, 185)) if randomize_rng else (65, 95, 135)
                    edge_col = tuple(min(255, c + 40) for c in crate_col)
                    cv2.rectangle(frame, (bu - half_w, tv), (bu + half_w, bv), crate_col, -1)
                    cv2.rectangle(frame, (bu - half_w, tv), (bu + half_w, bv), edge_col, 2)
                    cv2.line(frame, (bu - half_w, tv), (bu + half_w, bv), edge_col, 1)
                else:
                    pil_col = (randomize_rng.randint(65, 155), randomize_rng.randint(70, 155), randomize_rng.randint(80, 165)) if randomize_rng else (95, 100, 115)
                    edge_col = tuple(min(255, c + 40) for c in pil_col)
                    cv2.rectangle(frame, (bu - half_w, tv), (bu + half_w, bv), pil_col, -1)
                    cv2.rectangle(frame, (bu - half_w, tv), (bu + half_w, bv), edge_col, 1)

            elif kind == "veh":
                veh: dict[str, float | str] = obj  # type: ignore[assignment]
                vx_p, vy_p = float(veh["x"]), float(veh["y"])
                vtype = str(veh.get("type", "car"))
                vh = 2.4 if "truck" in vtype else (1.9 if "van" in vtype else 1.45)
                vr = 1.2 if "truck" in vtype else 0.95
                base = _proj(vx_p, vy_p, 0.0)
                top = _proj(vx_p, vy_p, vh)
                if base is None or top is None:
                    continue
                bu, bv, depth = base
                _, tv, _ = top
                hw = max(6, int((vr / depth) * focal_px))
                if bu + hw < 0 or bu - hw > width:
                    continue
                body_col = (60, 110, 210) if "truck" in vtype else ((55, 185, 225) if "van" in vtype else (220, 155, 55))
                cv2.ellipse(frame, (bu, bv), (hw, max(2, hw // 4)), 0, 0, 360, (20, 22, 26), -1)
                cv2.rectangle(frame, (bu - hw, tv + (bv - tv) // 3), (bu + hw, bv - 2), body_col, -1)
                cv2.rectangle(frame, (bu - int(hw * 0.72), tv), (bu + int(hw * 0.72), tv + (bv - tv) // 2), (170, 210, 235), -1)
                cv2.circle(frame, (bu - hw // 2, bv - 2), max(2, hw // 5), (25, 25, 28), -1)
                cv2.circle(frame, (bu + hw // 2, bv - 2), max(2, hw // 5), (25, 25, 28), -1)

            elif kind == "ped":
                p_idx, ep = obj  # type: ignore[misc]
                ex, ey, ephase = ep
                base = _proj(ex, ey, 0.0)
                head = _proj(ex, ey, 1.68)
                if base is None or head is None:
                    continue
                bu, bv, _ = base
                hu, hv, _ = head
                ph = max(14, bv - hv)
                pw = max(7, int(ph * 0.34))
                if bu + pw < 0 or bu - pw > width:
                    continue
                stride = int(math.sin(ephase) * max(2, pw // 4))
                leg_top = hv + int(ph * 0.56)
                coat = [(160, 120, 75), (90, 105, 125), (145, 95, 115)][p_idx % 3]
                cv2.line(frame, (bu - pw // 4, leg_top), (bu - pw // 4 - stride, bv), (45, 48, 56), max(2, pw // 4))
                cv2.line(frame, (bu + pw // 4, leg_top), (bu + pw // 4 + stride, bv), (45, 48, 56), max(2, pw // 4))
                cv2.rectangle(frame, (bu - pw // 2, hv + int(ph * 0.22)), (bu + pw // 2, leg_top), coat, -1)
                cv2.circle(frame, (hu, hv + max(3, int(ph * 0.11))), max(3, int(ph * 0.11)), (175, 195, 215), -1)

            else:
                # Target Person (diversified when randomize_rng is set; bright safety vest otherwise)
                base = _proj(self.person.x, self.person.y, 0.0)
                head = _proj(self.person.x, self.person.y, self.person.height)
                if base is None or head is None:
                    continue
                bu, bv, depth = base
                hu, hv, _ = head
                ph = max(20, bv - hv)
                pw = max(10, int(ph * 0.34))
                if bu + pw < 0 or bu - pw > width:
                    continue

                if randomize_rng is not None:
                    pants_col = randomize_rng.choice([(45, 45, 55), (95, 65, 45), (55, 75, 95), (35, 35, 38)])
                    shirt_col = randomize_rng.choice([
                        (20, 140, 255), (210, 210, 215), (45, 45, 50), (165, 75, 40),
                        (45, 50, 185), (55, 145, 70), (60, 185, 215), (140, 105, 155),
                    ])
                    skin_col = randomize_rng.choice([(175, 200, 225), (130, 160, 195), (95, 120, 160), (195, 215, 235)])
                else:
                    pants_col = (65, 65, 85)
                    shirt_col = (20, 140, 255)
                    skin_col = (180, 200, 225)

                stride = int(math.sin(self.person.walk_phase) * max(2, pw // 4))
                leg_top = hv + int(ph * 0.56)
                cv2.ellipse(frame, (bu, bv), (max(6, pw // 2), max(2, pw // 6)), 0, 0, 360, (22, 26, 22), -1)
                cv2.line(frame, (bu - pw // 4, leg_top), (bu - pw // 4 - stride, bv), pants_col, max(3, pw // 4))
                cv2.line(frame, (bu + pw // 4, leg_top), (bu + pw // 4 + stride, bv), pants_col, max(3, pw // 4))
                torso_top = hv + int(ph * 0.22)
                cv2.rectangle(frame, (bu - pw // 2, torso_top), (bu + pw // 2, leg_top), shirt_col, -1)
                if randomize_rng is not None:
                    arm_w = max(2, pw // 5)
                    cv2.line(frame, (bu - pw // 2, torso_top + 4), (bu - int(pw * 0.72), leg_top - stride // 2), shirt_col, arm_w)
                    cv2.line(frame, (bu + pw // 2, torso_top + 4), (bu + int(pw * 0.72), leg_top + stride // 2), shirt_col, arm_w)
                head_r = max(4, int(ph * 0.11))
                cv2.circle(frame, (hu, hv + head_r), head_r, skin_col, -1)

        if weather == "fog" and randomize_rng is None:
            fog_layer = np.full_like(frame, (175, 180, 184))
            frame = cv2.addWeighted(frame, 0.72, fog_layer, 0.28, 0)

        return frame
