"""OpenCV HUD renderer for detections, hand landmarks, voice feedback, and drone telemetry."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from core.commands import Detection, FlightState, GestureEvent, Telemetry
from perception.gesture_detector import HandObservation

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class HudRenderer:
    """Draws live perception overlays and drone flight status onto the camera frame."""

    def render(
        self,
        frame: np.ndarray,
        telemetry: Telemetry,
        detections: Sequence[Detection],
        locked_target: Detection | None,
        hands: Sequence[HandObservation],
        gesture_event: GestureEvent | None,
        engines: dict[str, str],
        deadband: float = 0.08,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # Center reticle & deadband zone
        cx, cy = w // 2, h // 2
        db_w, db_h = int(cx * deadband), int(cy * deadband)
        cv2.rectangle(canvas, (cx - db_w, cy - db_h), (cx + db_w, cy + db_h), (80, 95, 110), 1)
        cv2.drawMarker(canvas, (cx, cy), (180, 210, 230), cv2.MARKER_CROSS, 18, 1)

        # Object detections
        locked_id = locked_target.track_id if locked_target else None
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            is_locked = locked_target is not None and det.track_id == locked_id
            color = (40, 235, 120) if is_locked else (230, 170, 60)
            thickness = 3 if is_locked else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            tag = f"{det.label}#{det.track_id or '?'} {det.confidence:.2f}"
            if is_locked:
                tag = "[LOCK] " + tag
            cv2.putText(canvas, tag, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Hand landmarks
        for hand in hands:
            pts = [(int(px * w), int(py * h)) for px, py in hand.landmarks]
            for a, b in HAND_CONNECTIONS:
                if a < len(pts) and b < len(pts):
                    cv2.line(canvas, pts[a], pts[b], (255, 200, 60), 2)
            for p in pts:
                cv2.circle(canvas, p, 3, (0, 255, 255), -1)

        # Top status bar
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 66), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

        state_color = {
            FlightState.DISARMED: (170, 175, 185),
            FlightState.IDLE_HOVER: (90, 220, 250),
            FlightState.MANUAL_MOVE: (255, 200, 70),
            FlightState.FOLLOW_TARGET: (70, 240, 130),
            FlightState.LANDING: (255, 165, 60),
            FlightState.EMERGENCY_STOP: (60, 60, 255),
        }.get(telemetry.state, (220, 220, 220))

        cv2.putText(
            canvas,
            f"STATE: {telemetry.state.value}  |  ALT: {telemetry.z:.2f}m  |  BAT: {telemetry.battery_pct:.0f}%",
            (16, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            state_color,
            2,
        )
        cv2.putText(
            canvas,
            f"VEL(vx={telemetry.vx:+.2f}, vy={telemetry.vy:+.2f}, vz={telemetry.vz:+.2f}, yaw={telemetry.yaw_rate:+.1f}d/s)  |  ACT: {telemetry.last_action}",
            (16, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 225, 235),
            1,
        )

        # Sign & Voice panel (bottom-left)
        panel_y = h - 102
        cv2.rectangle(canvas, (12, panel_y), (470, h - 12), (18, 22, 28), -1)
        sign_txt = f"SIGN: {gesture_event.sign} ({gesture_event.held_ms}ms)" if gesture_event else f"SIGN: {telemetry.last_sign or 'NONE'}"
        cv2.putText(canvas, sign_txt, (22, panel_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 240, 255), 1)
        cv2.putText(
            canvas,
            f"VOICE [{engines.get('voice', 'text')}]: {telemetry.last_voice or '(waiting)'}",
            (22, panel_y + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 255, 180),
            1,
        )
        cv2.putText(
            canvas,
            "Keys: [O]Takeoff [F]Follow [L]Land [H]Hover [WASD]Move [X]E-STOP [R]Reset [Q]Quit",
            (22, panel_y + 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (175, 185, 195),
            1,
        )

        # Mini virtual top-down radar (bottom-right)
        radar_cx, radar_cy, radius = w - 68, h - 68, 48
        cv2.circle(canvas, (radar_cx, radar_cy), radius, (35, 42, 52), -1)
        cv2.circle(canvas, (radar_cx, radar_cy), radius, (90, 110, 130), 1)
        # Scale 10m arena into radar
        px = int(max(-radius + 6, min(radius - 6, telemetry.y * 8.0)))
        py = int(max(-radius + 6, min(radius - 6, -telemetry.x * 8.0)))
        dx, dy = radar_cx + px, radar_cy + py
        yaw_rad = math.radians(telemetry.yaw_deg)
        tip = (int(dx + math.sin(yaw_rad) * 12), int(dy - math.cos(yaw_rad) * 12))
        cv2.circle(canvas, (dx, dy), 5, state_color, -1)
        cv2.line(canvas, (dx, dy), tip, (255, 255, 255), 2)

        return canvas
