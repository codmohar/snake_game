"""
collision.py
------------
Geometric utilities for fruit slicing:
  * Line-segment vs. circle intersection (for trail-fruit overlap)
  * Velocity threshold gate (slow fingers don't cut)
"""

import math
from typing import List, Tuple


# Minimum finger velocity (pixels / second) required to cut a fruit.
MIN_CUT_VELOCITY: float = 350.0


def line_circle_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    center: Tuple[float, float],
    radius: float,
) -> bool:
    """
    Return True if the line segment P1→P2 passes through the circle
    defined by *center* and *radius*.

    Algorithm
    ---------
    Project the circle centre onto the infinite line through P1 and P2,
    clamp to the segment, then test the squared distance against r².
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    # Squared length of segment; treat degenerate (zero-length) as a point test
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-9:
        dist_sq = (center[0] - p1[0]) ** 2 + (center[1] - p1[1]) ** 2
        return dist_sq <= radius * radius

    # Parameter t of the closest point on the infinite line
    t = ((center[0] - p1[0]) * dx + (center[1] - p1[1]) * dy) / len_sq
    t = max(0.0, min(1.0, t))   # clamp to segment

    closest_x = p1[0] + t * dx
    closest_y = p1[1] + t * dy

    dist_sq = (center[0] - closest_x) ** 2 + (center[1] - closest_y) ** 2
    return dist_sq <= radius * radius


def check_cut(
    trail: List[Tuple[int, int]],
    fruit_center: Tuple[float, float],
    fruit_radius: float,
    finger_velocity: float,
    min_velocity: float = MIN_CUT_VELOCITY,
) -> bool:
    """
    Return True if the motion trail constitutes a valid cut of the given fruit.

    A cut is valid when:
      1. The finger velocity exceeds *min_velocity*.
      2. Any consecutive pair of trail points forms a segment that intersects
         the fruit's circular hitbox.

    Parameters
    ----------
    trail          : list of (x, y) positions, newest first
    fruit_center   : (cx, cy) of the fruit
    fruit_radius   : collision radius in pixels
    finger_velocity: current velocity magnitude (pixels / second)
    min_velocity   : threshold below which no cut is registered
    """
    if finger_velocity < min_velocity:
        return False

    if len(trail) < 2:
        return False

    # Only check the most recent segment (last two positions) for snappy response
    # Optionally expand to last N pairs for larger/slower sweeps
    pairs_to_check = min(len(trail) - 1, 4)
    for i in range(pairs_to_check):
        if line_circle_intersect(
            trail[i], trail[i + 1], fruit_center, fruit_radius
        ):
            return True

    return False
