"""
hand_tracker.py
---------------
MediaPipe Hands wrapper that extracts the index-finger tip position,
maintains a motion trail, and computes finger velocity.
"""

import math
import time
from collections import deque
from typing import Optional, Tuple, List

import cv2
import mediapipe as mp
import numpy as np


# ── Trail configuration ────────────────────────────────────────────────────────
TRAIL_MAX_LEN = 12          # number of positions kept in history
TRAIL_MIN_DIST = 4          # minimum pixel distance before adding a new point
TRAIL_COLOR_START = (255, 200, 50)   # bright yellow-orange at tip
TRAIL_COLOR_END   = (255, 80, 0)     # deep orange at tail
TRAIL_THICKNESS   = 4


class HandTracker:
    """
    Wraps MediaPipe Hands for single-hand tracking.

    Attributes
    ----------
    trail        : deque of (x, y) pixel positions (newest first)
    velocity     : float — pixels-per-second magnitude of recent movement
    is_detected  : bool  — True when a hand is visible in the current frame
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.70,
        min_tracking_confidence: float = 0.60,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.trail: deque = deque(maxlen=TRAIL_MAX_LEN)
        self.velocity: float = 0.0
        self.is_detected: bool = False

        # Timestamp of the previous frame for velocity calculation
        self._prev_time: float = time.perf_counter()

    # ── Public API ─────────────────────────────────────────────────────────────

    def process(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Process a single BGR frame from OpenCV.

        Returns the (x, y) pixel position of landmark 8 (index finger tip)
        in the *frame's* coordinate space, or None if no hand is found.

        Side-effects
        ------------
        * Updates ``self.trail``
        * Updates ``self.velocity`` (pixels / second)
        * Updates ``self.is_detected``
        """
        h, w = frame_bgr.shape[:2]
        now = time.perf_counter()
        dt = max(now - self._prev_time, 1e-5)  # avoid division by zero
        self._prev_time = now

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            self.is_detected = False
            # Decay velocity when hand disappears
            self.velocity = max(0.0, self.velocity - 200 * dt)
            return None

        # Take the first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]

        # Landmark 8 = INDEX_FINGER_TIP
        lm = hand_landmarks.landmark[8]
        px = int(lm.x * w)
        py = int(lm.y * h)

        # Only append if the finger moved enough (avoids noisy micro-jitter)
        if (
            not self.trail
            or _dist(self.trail[0], (px, py)) >= TRAIL_MIN_DIST
        ):
            self.trail.appendleft((px, py))

        # Velocity = distance between last two trail points / delta time
        if len(self.trail) >= 2:
            raw_dist = _dist(self.trail[0], self.trail[1])
            # Smooth velocity with exponential moving average
            target_vel = raw_dist / dt
            self.velocity = 0.4 * self.velocity + 0.6 * target_vel
        else:
            self.velocity = 0.0

        self.is_detected = True
        return (px, py)

    def draw_trail(self, frame: np.ndarray) -> None:
        """
        Render a smooth, colour-gradient trail on *frame* (in-place).
        Newest point → bright, oldest → dim.
        """
        pts = list(self.trail)
        if len(pts) < 2:
            return

        n = len(pts)
        for i in range(n - 1):
            t = i / max(n - 2, 1)           # 0.0 (tip) … 1.0 (tail)
            color = _lerp_color(TRAIL_COLOR_START, TRAIL_COLOR_END, t)
            thickness = max(1, int(TRAIL_THICKNESS * (1 - t * 0.6)))

            # Glow pass (wider, semi-transparent look via alpha blending)
            overlay = frame.copy()
            cv2.line(overlay, pts[i], pts[i + 1], color, thickness + 4)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            # Core line
            cv2.line(frame, pts[i], pts[i + 1], color, thickness)

        # Bright dot at fingertip
        if pts:
            cv2.circle(frame, pts[0], 6, (255, 255, 255), -1)
            cv2.circle(frame, pts[0], 9, TRAIL_COLOR_START, 2)

    def get_trail_list(self) -> List[Tuple[int, int]]:
        """Return trail as a plain list (newest first)."""
        return list(self.trail)

    def release(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _dist(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _lerp_color(
    c_start: Tuple[int, int, int],
    c_end: Tuple[int, int, int],
    t: float,
) -> Tuple[int, int, int]:
    """Linear interpolate between two BGR/RGB colours."""
    t = max(0.0, min(1.0, t))
    return tuple(int(c_start[i] + (c_end[i] - c_start[i]) * t) for i in range(3))
