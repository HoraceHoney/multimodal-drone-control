"""Split-screen simulator viewport: Drone FPV camera, 3D/top-down arena, webcam PiP, and telemetry."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from core.commands import Detection, FlightState, GestureEvent, Telemetry
from core.obstacle_avoidance import AvoidanceResult
from perception.gesture_detector import HandObservation
from sim_world.world import SimWorld
from ui.hud import HAND_CONNECTIONS


class SimViewportRenderer:
    """Renders a 1280x660 presentation window with FPV camera + 3D arena + controls."""

    def __init__(self, panel_w: int = 640, panel_h: int = 520, footer_h: int = 140) -> None:
        self.panel_w = panel_w
        self.panel_h = panel_h
        self.footer_h = footer_h

    def _world_to_map(
        self,
        wx: float,
        wy: float,
        arena_half: float,
    ) -> tuple[int, int]:
        """Map world coordinates (+X up/north, +Y right/east) to right-panel pixels."""
        margin = 34
        usable = min(self.panel_w, self.panel_h) - 2 * margin
        scale = usable / (2.0 * arena_half)
        cx = self.panel_w // 2
        cy = self.panel_h // 2
        px = int(cx + wy * scale)
        py = int(cy - wx * scale)
        return px, py

    def _render_fpv_panel(
        self,
        fpv_raw: np.ndarray,
        telemetry: Telemetry,
        detections: Sequence[Detection],
        locked_target: Detection | None,
        avoidance: AvoidanceResult,
        webcam_frame: np.ndarray | None,
        hands: Sequence[HandObservation],
    ) -> np.ndarray:
        panel = cv2.resize(fpv_raw, (self.panel_w, self.panel_h))
        h, w = panel.shape[:2]
        cx, cy = w // 2, h // 2

        # Visual servo reticle & deadband
        db_w, db_h = int(cx * 0.08), int(cy * 0.08)
        cv2.rectangle(panel, (cx - db_w, cy - db_h), (cx + db_w, cy + db_h), (90, 120, 140), 1)
        cv2.drawMarker(panel, (cx, cy), (200, 230, 255), cv2.MARKER_CROSS, 18, 1)

        # CV detections on FPV image
        locked_id = locked_target.track_id if locked_target else None
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            is_locked = locked_target is not None and det.track_id == locked_id
            color = (40, 240, 120) if is_locked else (255, 190, 60)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 3 if is_locked else 2)
            label = f"{'[LOCK] ' if is_locked else ''}{det.label}#{det.track_id or '?'} {det.confidence:.2f}"
            cv2.putText(panel, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Top header
        cv2.rectangle(panel, (0, 0), (w, 34), (16, 20, 26), -1)
        cv2.putText(
            panel,
            "DRONE ONBOARD FPV CAMERA (CV DETECTION)",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (180, 225, 255),
            1,
        )

        # Obstacle proximity warning banner (bottom-right of FPV panel to stay clear of target label)
        if avoidance.avoidance_active:
            bw = 296
            bx0, by0 = w - bw - 12, h - 42
            cv2.rectangle(panel, (bx0, by0), (w - 12, h - 12), (25, 45, 165), -1)
            cv2.putText(
                panel,
                f"AVOIDING OBSTACLE ({avoidance.min_clearance_m:.2f}m)",
                (bx0 + 10, by0 + 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (120, 230, 255),
                2,
            )

        # Optional Webcam Hand-Sign PiP in bottom-left
        if webcam_frame is not None:
            pip_w, pip_h = 176, 112
            pip = cv2.resize(webcam_frame, (pip_w, pip_h))
            for hand in hands:
                pts = [(int(px * pip_w), int(py * pip_h)) for px, py in hand.landmarks]
                for a, b in HAND_CONNECTIONS:
                    if a < len(pts) and b < len(pts):
                        cv2.line(pip, pts[a], pts[b], (255, 200, 60), 1)
                for p in pts:
                    cv2.circle(pip, p, 2, (0, 255, 255), -1)
            x0, y0 = 12, h - pip_h - 12
            panel[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip
            cv2.rectangle(panel, (x0, y0), (x0 + pip_w, y0 + pip_h), (110, 175, 230), 2)
            cv2.putText(panel, "HAND SIGN CAM", (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1)

        return panel

    def _render_world_panel(
        self,
        world: SimWorld,
        telemetry: Telemetry,
        avoidance: AvoidanceResult,
        rotor_phase: float,
    ) -> np.ndarray:
        panel = np.zeros((self.panel_h, self.panel_w, 3), dtype=np.uint8)
        panel[:] = (22, 26, 33)
        half = world.arena_half_size
        margin = 34
        scale = (min(self.panel_w, self.panel_h) - 2 * margin) / (2.0 * half)

        # Arena border + grid
        tl = self._world_to_map(half, -half, half)
        br = self._world_to_map(-half, half, half)
        cv2.rectangle(panel, tl, br, (55, 70, 88), 2)
        for g in range(-int(half), int(half) + 1):
            p1 = self._world_to_map(g, -half, half)
            p2 = self._world_to_map(g, half, half)
            cv2.line(panel, p1, p2, (34, 42, 52), 1)
            q1 = self._world_to_map(-half, g, half)
            q2 = self._world_to_map(half, g, half)
            cv2.line(panel, q1, q2, (34, 42, 52), 1)

        # Drone flight trail
        if len(world.drone_trail) >= 2:
            pts = [self._world_to_map(px, py, half) for px, py, _ in world.drone_trail]
            for i in range(1, len(pts)):
                cv2.line(panel, pts[i - 1], pts[i], (75, 165, 215), 2)

        # Obstacles (with 3D extruded top cap + influence halo)
        for obs in world.obstacles:
            ox, oy = self._world_to_map(obs.x, obs.y, half)
            r_px = max(6, int(obs.radius * scale))
            halo_px = int((obs.radius + 1.0) * scale)
            cv2.circle(panel, (ox, oy), halo_px, (42, 48, 60), 1)

            base_col = {"tree": (45, 130, 60), "crate": (75, 110, 155), "pillar": (105, 112, 128)}.get(
                obs.kind, (110, 110, 125)
            )
            top_col = {"tree": (75, 185, 95), "crate": (110, 155, 210), "pillar": (150, 160, 178)}.get(
                obs.kind, (150, 150, 165)
            )
            elev_px = int(obs.height * 6)
            cv2.circle(panel, (ox, oy), r_px, base_col, -1)
            cv2.circle(panel, (ox, oy - elev_px), max(4, int(r_px * 0.85)), top_col, -1)
            cv2.putText(panel, f"#{obs.obs_id}", (ox - 8, oy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 240, 245), 1)

        # Walking person
        px, py = self._world_to_map(world.person.x, world.person.y, half)
        cv2.circle(panel, (px, py), 11, (20, 140, 255), -1)
        cv2.circle(panel, (px, py), 15, (40, 235, 130) if telemetry.state == FlightState.FOLLOW_TARGET else (180, 190, 200), 2)
        hx = int(px + math.sin(world.person.heading_rad) * 18)
        hy = int(py - math.cos(world.person.heading_rad) * 18)
        cv2.arrowedLine(panel, (px, py), (hx, hy), (255, 235, 140), 2, tipLength=0.35)
        cv2.putText(panel, "PERSON", (px - 22, py - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 215, 130), 1)

        # Drone position, LiDAR rays, FOV cone, shadow, and spinning rotors
        dx, dy = self._world_to_map(telemetry.x, telemetry.y, half)
        yaw_rad = math.radians(telemetry.yaw_deg)

        # LiDAR obstacle rays
        for rel_ang, dist_m in avoidance.ray_distances:
            w_ang = yaw_rad + rel_ang
            rx = telemetry.x + math.cos(w_ang) * dist_m
            ry = telemetry.y + math.sin(w_ang) * dist_m
            rpx, rpy = self._world_to_map(rx, ry, half)
            ray_col = (50, 205, 95) if dist_m > 2.2 else ((50, 210, 255) if dist_m > 1.2 else (60, 70, 255))
            cv2.line(panel, (dx, dy), (rpx, rpy), ray_col, 1)

        # Camera FOV cone
        fov_len = 3.2
        for offset_deg in (-28.0, 28.0):
            ang = math.radians(telemetry.yaw_deg + offset_deg)
            fx, fy = self._world_to_map(telemetry.x + math.cos(ang) * fov_len, telemetry.y + math.sin(ang) * fov_len, half)
            cv2.line(panel, (dx, dy), (fx, fy), (130, 180, 220), 1)

        # Ground shadow & elevated quadrotor body
        elev = int(telemetry.z * 14)
        drone_cx, drone_cy = dx, dy - elev
        if telemetry.z > 0.05:
            cv2.circle(panel, (dx, dy), 7, (12, 14, 18), -1)
            cv2.line(panel, (dx, dy), (drone_cx, drone_cy), (100, 120, 140), 1)

        arm_len = 14
        for arm_deg in (45.0, 135.0, 225.0, 315.0):
            a = yaw_rad + math.radians(arm_deg)
            mx = int(drone_cx + math.sin(a) * arm_len)
            my = int(drone_cy - math.cos(a) * arm_len)
            cv2.line(panel, (drone_cx, drone_cy), (mx, my), (220, 225, 235), 2)
            cv2.circle(panel, (mx, my), 6, (90, 220, 255) if telemetry.armed else (120, 125, 135), 1)
            if telemetry.armed:
                blade_a = rotor_phase + arm_deg
                bx1 = int(mx + math.cos(blade_a) * 6)
                by1 = int(my + math.sin(blade_a) * 6)
                bx2 = int(mx - math.cos(blade_a) * 6)
                by2 = int(my - math.sin(blade_a) * 6)
                cv2.line(panel, (bx1, by1), (bx2, by2), (240, 250, 255), 1)

        # Nose heading arrow
        nose_x = int(drone_cx + math.sin(yaw_rad) * 20)
        nose_y = int(drone_cy - math.cos(yaw_rad) * 20)
        cv2.arrowedLine(panel, (drone_cx, drone_cy), (nose_x, nose_y), (60, 255, 170), 2, tipLength=0.4)
        cv2.putText(panel, f"DRONE ({telemetry.z:.1f}m)", (drone_cx + 14, drone_cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 240, 255), 1)

        # Header
        cv2.rectangle(panel, (0, 0), (self.panel_w, 34), (16, 20, 26), -1)
        cv2.putText(
            panel,
            f"3D ARENA VIEW  |  OBSTACLES: {len(world.obstacles)}  |  COLLISIONS: {world.collision_count}",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (180, 225, 255),
            1,
        )
        return panel

    def render(
        self,
        fpv_raw: np.ndarray,
        world: SimWorld,
        telemetry: Telemetry,
        detections: Sequence[Detection],
        locked_target: Detection | None,
        avoidance: AvoidanceResult,
        webcam_frame: np.ndarray | None,
        hands: Sequence[HandObservation],
        gesture_event: GestureEvent | None,
        voice_engine: str,
        rotor_phase: float,
    ) -> np.ndarray:
        left = self._render_fpv_panel(fpv_raw, telemetry, detections, locked_target, avoidance, webcam_frame, hands)
        right = self._render_world_panel(world, telemetry, avoidance, rotor_phase)
        top_row = np.hstack([left, right])
        cv2.line(top_row, (self.panel_w, 0), (self.panel_w, self.panel_h), (70, 85, 105), 2)

        total_w = self.panel_w * 2
        footer = np.zeros((self.footer_h, total_w, 3), dtype=np.uint8)
        footer[:] = (16, 20, 26)
        cv2.line(footer, (0, 0), (total_w, 0), (70, 85, 105), 2)

        state_color = {
            FlightState.DISARMED: (170, 175, 185),
            FlightState.IDLE_HOVER: (90, 220, 250),
            FlightState.MANUAL_MOVE: (255, 200, 70),
            FlightState.FOLLOW_TARGET: (70, 240, 130),
            FlightState.LANDING: (255, 165, 60),
            FlightState.EMERGENCY_STOP: (60, 60, 255),
        }.get(telemetry.state, (220, 220, 220))

        cv2.putText(
            footer,
            f"STATE: {telemetry.state.value}   POS: ({telemetry.x:+.2f}, {telemetry.y:+.2f}, {telemetry.z:.2f}m)   YAW: {telemetry.yaw_deg:.0f}deg   BAT: {telemetry.battery_pct:.0f}%",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            state_color,
            2,
        )
        cv2.putText(
            footer,
            f"CMD VEL: vx={telemetry.vx:+.2f} vy={telemetry.vy:+.2f} vz={telemetry.vz:+.2f} yaw={telemetry.yaw_rate:+.1f}d/s   |   MIN OBSTACLE CLEARANCE: {avoidance.min_clearance_m:.2f}m   |   ACT: {telemetry.last_action}",
            (18, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 228, 238),
            1,
        )

        sign_txt = f"{gesture_event.sign} ({gesture_event.held_ms}ms)" if gesture_event else (telemetry.last_sign or "NONE")
        cv2.putText(
            footer,
            f"SIGN: {sign_txt}     |     VOICE [{voice_engine}]: {telemetry.last_voice or '(type command in terminal or speak)'}",
            (18, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (140, 245, 205),
            1,
        )
        cv2.putText(
            footer,
            "Controls: [O]Takeoff  [F]Follow Person  [L]Land  [H]Hover  [W/A/S/D]Move  [N]New Random Obstacles  [P]Pause Person  [X]E-STOP  [R]Reset  [Q]Quit",
            (18, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (175, 190, 210),
            1,
        )
        return np.vstack([top_row, footer])
