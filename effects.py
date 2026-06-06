"""
effects.py
----------
Visual effect systems:
  * ParticleSystem  — burst of coloured dots on slice
  * ComboText       — floating score/combo label animation
  * SliceSpark      — instant white spark along the cut line
  * ScreenFlash     — brief full-screen colour overlay
"""

import math
import random
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ── Particle System ────────────────────────────────────────────────────────────

class Particle:
    """Single particle in a burst effect."""

    def __init__(
        self,
        x: float,
        y: float,
        color: Tuple[int, int, int],
        speed: float,
        angle: float,
        life: float,
        size: int,
    ) -> None:
        self.x = x
        self.y = y
        self.color = color
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.life = life        # remaining seconds
        self.max_life = life
        self.size = size
        self.dead = False

    def update(self, dt: float) -> None:
        gravity = 300.0
        self.x  += self.vx * dt
        self.vy += gravity * dt
        self.y  += self.vy * dt
        self.life -= dt
        if self.life <= 0:
            self.dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self.dead:
            return
        t = self.life / self.max_life          # 1→0 over lifetime
        alpha = t
        size = max(1, int(self.size * t))
        cx, cy = int(self.x), int(self.y)

        fh, fw = frame.shape[:2]
        if 0 <= cx < fw and 0 <= cy < fh:
            # Additive-style overlay for glow
            overlay = frame.copy()
            cv2.circle(overlay, (cx, cy), size, self.color, -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


class ParticleSystem:
    """
    Manages a collection of Particle objects.
    Call ``emit`` to spawn a burst, then ``update_draw`` each frame.
    """

    def __init__(self) -> None:
        self._particles: List[Particle] = []

    def emit(
        self,
        pos: Tuple[float, float],
        color: Tuple[int, int, int],
        n: int = 22,
        speed_range: Tuple[float, float] = (80.0, 380.0),
        life_range: Tuple[float, float] = (0.4, 0.9),
        size_range: Tuple[int, int] = (3, 8),
    ) -> None:
        """Spawn *n* particles at *pos* in a full 360° burst."""
        for _ in range(n):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(*speed_range)
            life  = random.uniform(*life_range)
            size  = random.randint(*size_range)

            # Slightly brighten or vary the colour
            c = tuple(min(255, max(0, ch + random.randint(-40, 40))) for ch in color)
            self._particles.append(
                Particle(pos[0], pos[1], c, speed, angle, life, size)
            )

    def emit_juice(
        self,
        pos: Tuple[float, float],
        fruit_color: Tuple[int, int, int],
    ) -> None:
        """Themed burst imitating juice/pulp spray from a sliced fruit."""
        # Large, slower drops
        self.emit(pos, fruit_color, n=14, speed_range=(60, 250), size_range=(5, 12))
        # Fine mist
        white = (220, 220, 220)
        self.emit(pos, white, n=10, speed_range=(150, 420), size_range=(2, 4))

    def update_draw(self, frame: np.ndarray, dt: float) -> None:
        """Update all particles and draw live ones on *frame*."""
        for p in self._particles:
            if not p.dead:
                p.update(dt)
                p.draw(frame)
        # Prune dead particles periodically
        self._particles = [p for p in self._particles if not p.dead]

    def clear(self) -> None:
        self._particles.clear()


# ── Combo Text Animation ───────────────────────────────────────────────────────

class ComboText:
    """
    Floating text that rises and fades, shown on combo cuts.
    """

    def __init__(
        self,
        text: str,
        pos: Tuple[int, int],
        color: Tuple[int, int, int] = (255, 220, 30),
        duration: float = 1.1,
        rise_speed: float = 90.0,
        scale: float = 1.4,
    ) -> None:
        self.text = text
        self.x = float(pos[0])
        self.y = float(pos[1])
        self.color = color
        self.duration = duration
        self.remaining = duration
        self.rise_speed = rise_speed
        self.scale = scale
        self.dead = False

    def update(self, dt: float) -> None:
        self.y -= self.rise_speed * dt
        self.remaining -= dt
        if self.remaining <= 0:
            self.dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self.dead:
            return
        alpha = self.remaining / self.duration
        font_scale = self.scale * (0.8 + 0.4 * (1 - alpha))  # pop-then-shrink

        cx, cy = int(self.x), int(self.y)
        _draw_outlined_text(
            frame,
            self.text,
            (cx, cy),
            font_scale,
            self.color,
            alpha,
        )


# ── Slice Spark ────────────────────────────────────────────────────────────────

class SliceSpark:
    """
    A short-lived bright line across the cut direction.
    """

    def __init__(
        self,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        duration: float = 0.12,
    ) -> None:
        self.p1 = p1
        self.p2 = p2
        self.remaining = duration
        self.duration = duration
        self.dead = False

    def update(self, dt: float) -> None:
        self.remaining -= dt
        if self.remaining <= 0:
            self.dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self.dead:
            return
        alpha = self.remaining / self.duration
        overlay = frame.copy()
        # White core
        cv2.line(overlay, self.p1, self.p2, (255, 255, 255), 3)
        # Yellow glow
        cv2.line(overlay, self.p1, self.p2, (80, 220, 255), 6)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ── Screen Flash ───────────────────────────────────────────────────────────────

class ScreenFlash:
    """Brief full-screen colour overlay (used on miss / game over)."""

    def __init__(
        self,
        color: Tuple[int, int, int] = (0, 0, 200),
        duration: float = 0.25,
        max_alpha: float = 0.35,
    ) -> None:
        self.color = color
        self.duration = duration
        self.max_alpha = max_alpha
        self.remaining = duration
        self.dead = False

    def update(self, dt: float) -> None:
        self.remaining -= dt
        if self.remaining <= 0:
            self.dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self.dead:
            return
        alpha = (self.remaining / self.duration) * self.max_alpha
        overlay = np.full_like(frame, self.color, dtype=np.uint8)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _draw_outlined_text(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int],
    alpha: float = 1.0,
    thickness: int = 2,
    font=cv2.FONT_HERSHEY_DUPLEX,
) -> None:
    """Draw text with a black outline and controlled opacity."""
    overlay = frame.copy()
    x, y = pos

    # Measure text to centre it
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    ox = x - tw // 2
    oy = y + th // 2

    # Black outline
    cv2.putText(overlay, text, (ox, oy), font, font_scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    # Coloured fill
    cv2.putText(overlay, text, (ox, oy), font, font_scale, color, thickness, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
