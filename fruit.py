"""
fruit.py
--------
Fruit class, FruitHalf class, and spawning helpers.

Each Fruit launches from the bottom of the screen, arcs upward under
simulated gravity, rotates, and can be sliced into two FruitHalf objects
that fly apart and fade out.
"""

import math
import random
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ── Physics constants ──────────────────────────────────────────────────────────
GRAVITY: float = 800.0          # pixels / second²  (downward)
HALF_GRAVITY: float = 600.0     # gravity applied to fruit halves
HALF_FADE_SPEED: float = 220.0  # alpha units / second (255 → 0)

# Fruit types with display colour (BGR) and size
FRUIT_CONFIGS: Dict[str, Dict] = {
    "apple":      {"color": (30,  60,  210), "radius": 38, "label": "Apple"},
    "orange":     {"color": (20, 130,  240), "radius": 36, "label": "Orange"},
    "watermelon": {"color": (40, 180,  70),  "radius": 48, "label": "Watermelon"},
    "banana":     {"color": (20, 210,  230), "radius": 32, "label": "Banana"},
}

FRUIT_TYPES: List[str] = list(FRUIT_CONFIGS.keys())

# Slice velocity — halves scatter horizontally by this amount
HALF_SCATTER: float = 180.0


class Fruit:
    """
    A single falling/rising fruit projectile.

    Attributes
    ----------
    x, y        : current centre position (float pixels)
    vx, vy      : velocity (pixels / second)
    radius      : collision radius (pixels)
    fruit_type  : string key into FRUIT_CONFIGS
    rotation    : current angle in degrees
    rot_speed   : degrees per second
    sliced      : True once the fruit has been cut (prevents double-cuts)
    alpha       : 0–255 opacity (used for death fade)
    image       : OpenCV BGRA image loaded from disk or generated
    """

    def __init__(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        fruit_type: str,
        images: Dict[str, np.ndarray],
    ) -> None:
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy

        cfg = FRUIT_CONFIGS[fruit_type]
        self.radius: int = cfg["radius"]
        self.fruit_type: str = fruit_type
        self.color: Tuple[int, int, int] = cfg["color"]

        self.rotation: float = random.uniform(0, 360)
        self.rot_speed: float = random.uniform(-220, 220)

        self.sliced: bool = False
        self.alpha: int = 255
        self._spawn_time: float = time.perf_counter()

        # Pre-scaled image from the asset dictionary (may be None)
        raw = images.get(fruit_type)
        if raw is not None:
            d = self.radius * 2
            self.image: Optional[np.ndarray] = cv2.resize(raw, (d, d))
        else:
            self.image = None

    # ── Update ─────────────────────────────────────────────────────────────────

    def update(self, dt: float) -> None:
        """Advance physics by *dt* seconds."""
        self.vy += GRAVITY * dt
        self.x  += self.vx * dt
        self.y  += self.vy * dt
        self.rotation += self.rot_speed * dt

    def is_offscreen(self, screen_w: int, screen_h: int) -> bool:
        """True when the fruit has left the visible area."""
        return (
            self.y > screen_h + self.radius + 50
            or self.x < -self.radius - 50
            or self.x > screen_w + self.radius + 50
        )

    # ── Rendering ──────────────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray) -> None:
        """Draw the fruit on *frame* using its image or a fallback circle."""
        cx, cy = int(self.x), int(self.y)

        if self.image is not None:
            _draw_rotated_image(frame, self.image, cx, cy, self.rotation, self.alpha)
        else:
            _draw_fallback_circle(frame, cx, cy, self.radius, self.color, self.rotation)

    # ── Slice generation ───────────────────────────────────────────────────────

    def make_halves(
        self,
        trail_dir: Tuple[float, float],
        images: Dict[str, np.ndarray],
    ) -> List["FruitHalf"]:
        """
        Create two FruitHalf objects that scatter from this fruit's position.

        *trail_dir* is the normalised direction vector of the last finger stroke;
        halves scatter perpendicular to it.
        """
        # Perpendicular scatter direction
        perp_x = -trail_dir[1]
        perp_y =  trail_dir[0]

        halves = []
        for sign in (+1, -1):
            hvx = self.vx + sign * perp_x * HALF_SCATTER
            hvy = self.vy - 120 + sign * perp_y * HALF_SCATTER * 0.5
            halves.append(
                FruitHalf(
                    x=self.x,
                    y=self.y,
                    vx=hvx,
                    vy=hvy,
                    radius=self.radius,
                    fruit_type=self.fruit_type,
                    color=self.color,
                    side=sign,
                    images=images,
                )
            )
        return halves


class FruitHalf:
    """
    One half of a sliced fruit.  Falls under gravity and fades out.
    """

    def __init__(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        radius: int,
        fruit_type: str,
        color: Tuple[int, int, int],
        side: int,               # +1 = left half, -1 = right half
        images: Dict[str, np.ndarray],
    ) -> None:
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = radius
        self.fruit_type = fruit_type
        self.color = color
        self.side = side

        self.rotation: float = random.uniform(0, 360)
        self.rot_speed: float = random.uniform(-300, 300)
        self.alpha: float = 255.0
        self.dead: bool = False

        raw = images.get(fruit_type)
        self.image: Optional[np.ndarray] = None
        if raw is not None:
            d = radius * 2
            self.image = cv2.resize(raw, (d, d))

    def update(self, dt: float) -> None:
        self.vy += HALF_GRAVITY * dt
        self.x  += self.vx * dt
        self.y  += self.vy * dt
        self.rotation += self.rot_speed * dt
        self.alpha = max(0.0, self.alpha - HALF_FADE_SPEED * dt)
        if self.alpha <= 0:
            self.dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self.dead:
            return
        cx, cy = int(self.x), int(self.y)
        alpha_i = int(self.alpha)

        if self.image is not None:
            _draw_rotated_image(frame, self.image, cx, cy, self.rotation, alpha_i)
        else:
            # Fallback: draw semi-circle using ellipse
            overlay = frame.copy()
            start_angle = 0 if self.side > 0 else 180
            cv2.ellipse(
                overlay,
                (cx, cy),
                (self.radius, self.radius),
                0,
                start_angle,
                start_angle + 180,
                self.color,
                -1,
            )
            cv2.addWeighted(overlay, alpha_i / 255.0, frame, 1 - alpha_i / 255.0, 0, frame)


# ── Spawning ───────────────────────────────────────────────────────────────────

def spawn_fruit(
    screen_w: int,
    screen_h: int,
    images: Dict[str, np.ndarray],
) -> "Fruit":
    """
    Create a new Fruit that launches from the bottom of the screen.

    Launch position: random x, just below the bottom edge.
    Velocity: random upward vy, small random vx for curve trajectory.
    """
    fruit_type = random.choice(FRUIT_TYPES)

    # Spawn along the bottom, avoiding edges
    margin = int(screen_w * 0.12)
    x = random.uniform(margin, screen_w - margin)
    y = screen_h + FRUIT_CONFIGS[fruit_type]["radius"] + 10

    # Upward launch speed chosen to reach 40–70 % of screen height
    vy = -random.uniform(screen_h * 0.85, screen_h * 1.10)
    vx = random.uniform(-110, 110)

    return Fruit(x=x, y=y, vx=vx, vy=vy, fruit_type=fruit_type, images=images)


# ── Internal drawing helpers ───────────────────────────────────────────────────

def _draw_rotated_image(
    frame: np.ndarray,
    img_bgra: np.ndarray,
    cx: int,
    cy: int,
    angle: float,
    alpha_override: int = 255,
) -> None:
    """
    Blit a BGRA image centred at (cx, cy), rotated by *angle* degrees,
    with overall opacity *alpha_override* (0–255).
    """
    h, w = img_bgra.shape[:2]

    # Rotation matrix around image centre
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img_bgra, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # Destination rectangle on frame
    x1 = cx - w // 2
    y1 = cy - h // 2
    x2 = x1 + w
    y2 = y1 + h

    fh, fw = frame.shape[:2]

    # Source crop (when near frame edge)
    sx1 = max(-x1, 0)
    sy1 = max(-y1, 0)
    sx2 = w - max(x2 - fw, 0)
    sy2 = h - max(y2 - fh, 0)

    dx1 = max(x1, 0)
    dy1 = max(y1, 0)
    dx2 = dx1 + (sx2 - sx1)
    dy2 = dy1 + (sy2 - sy1)

    if dx2 <= dx1 or dy2 <= dy1 or sx2 <= sx1 or sy2 <= sy1:
        return

    roi_src = rotated[sy1:sy2, sx1:sx2]
    roi_dst = frame[dy1:dy2, dx1:dx2]

    if roi_src.shape[2] == 4:
        # BGRA: blend using alpha channel
        a = roi_src[:, :, 3:4].astype(np.float32) / 255.0
        a *= alpha_override / 255.0
        bgr = roi_src[:, :, :3].astype(np.float32)
        roi_dst[:] = (bgr * a + roi_dst.astype(np.float32) * (1 - a)).astype(np.uint8)
    else:
        roi_dst[:] = roi_src[:, :, :3]


def _draw_fallback_circle(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: Tuple[int, int, int],
    rotation: float,
) -> None:
    """Draw a stylised circle as a fruit fallback when no PNG is available."""
    # Shadow
    cv2.circle(frame, (cx + 3, cy + 4), radius, (20, 20, 20), -1)
    # Main body
    cv2.circle(frame, (cx, cy), radius, color, -1)
    # Highlight
    off = max(1, radius // 3)
    bright = tuple(min(255, c + 80) for c in color)
    cv2.circle(frame, (cx - off, cy - off), radius // 3, bright, -1)
    # Thin border
    cv2.circle(frame, (cx, cy), radius, (0, 0, 0), 2)

    # Decorative line simulating a stem or mark
    angle_rad = math.radians(rotation)
    lx = int(cx + radius * 0.6 * math.cos(angle_rad))
    ly = int(cy + radius * 0.6 * math.sin(angle_rad))
    cv2.line(frame, (cx, cy), (lx, ly), (0, 0, 0), 2)
