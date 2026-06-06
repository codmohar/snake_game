"""
game.py
-------
GameManager — the authoritative source of game state.

Manages:
  * Game state machine  (MENU → PLAYING → PAUSED → GAME_OVER)
  * Score, lives, combo counter
  * Fruit spawning schedule
  * Missed-fruit detection
"""

import time
import random
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np

from fruit import Fruit, FruitHalf, spawn_fruit, FRUIT_CONFIGS


# ── Game State ─────────────────────────────────────────────────────────────────

class GameState(Enum):
    MENU      = auto()
    PLAYING   = auto()
    PAUSED    = auto()
    GAME_OVER = auto()


# ── Tuning constants ───────────────────────────────────────────────────────────

INITIAL_LIVES:        int   = 3
COMBO_WINDOW:         float = 1.8    # seconds — cuts within this window count as combo
SPAWN_INTERVAL_INIT:  float = 1.30   # seconds between spawns at game start
SPAWN_INTERVAL_MIN:   float = 0.55   # fastest possible spawn interval
SPAWN_SPEED_INCREASE: float = 0.015  # interval reduction per fruit successfully cut
SCORE_PER_CUT:        int   = 10     # base score per fruit


class GameManager:
    """
    Central game logic controller.

    Usage
    -----
    ::

        gm = GameManager(screen_w=640, screen_h=480, images={...})
        gm.start()

        while running:
            dt = ...
            gm.update(dt)

            for fruit in gm.fruits:
                fruit.draw(frame)

            if gm.state == GameState.GAME_OVER:
                ...
    """

    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        images: Dict[str, np.ndarray],
    ) -> None:
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.images   = images

        # Runtime state (initialised properly in reset())
        self.state: GameState = GameState.MENU

        self.score:          int   = 0
        self.high_score:     int   = 0
        self.lives:          int   = INITIAL_LIVES
        self.combo:          int   = 0
        self.combo_timer:    float = 0.0
        self.total_cuts:     int   = 0   # for spawn speed scaling

        self.fruits:       List[Fruit]     = []
        self.fruit_halves: List[FruitHalf] = []

        self._spawn_timer:    float = 0.0
        self._spawn_interval: float = SPAWN_INTERVAL_INIT

        self._game_start_time: float = 0.0

    # ── State transitions ──────────────────────────────────────────────────────

    def start(self) -> None:
        """Transition from MENU (or GAME_OVER) → PLAYING."""
        self.reset()
        self.state = GameState.PLAYING
        self._game_start_time = time.perf_counter()

    def pause(self) -> None:
        if self.state == GameState.PLAYING:
            self.state = GameState.PAUSED

    def resume(self) -> None:
        if self.state == GameState.PAUSED:
            self.state = GameState.PLAYING

    def toggle_pause(self) -> None:
        if self.state == GameState.PLAYING:
            self.pause()
        elif self.state == GameState.PAUSED:
            self.resume()

    def reset(self) -> None:
        """Reinitialise all mutable state for a fresh game."""
        self.score          = 0
        self.lives          = INITIAL_LIVES
        self.combo          = 0
        self.combo_timer    = 0.0
        self.total_cuts     = 0
        self.fruits         = []
        self.fruit_halves   = []
        self._spawn_timer   = 0.0
        self._spawn_interval = SPAWN_INTERVAL_INIT

    # ── Per-frame update ───────────────────────────────────────────────────────

    def update(self, dt: float) -> None:
        """
        Advance all game systems by *dt* seconds.
        Must only be called in PLAYING state.
        """
        if self.state != GameState.PLAYING:
            return

        self._update_combo(dt)
        self._update_spawner(dt)
        self._update_fruits(dt)
        self._update_halves(dt)

    # ── Cut / miss callbacks (called by main loop after collision) ─────────────

    def register_cut(self, fruit: Fruit) -> Tuple[int, int]:
        """
        Mark *fruit* as sliced, update score and combo.

        Returns
        -------
        (points_earned, current_combo)
        """
        if fruit.sliced:
            return 0, self.combo

        fruit.sliced = True

        # Combo logic
        self.combo += 1
        self.combo_timer = COMBO_WINDOW

        multiplier = max(1, self.combo)
        points = SCORE_PER_CUT * multiplier
        self.score += points
        self.high_score = max(self.high_score, self.score)

        self.total_cuts += 1
        # Gradually speed up spawning
        self._spawn_interval = max(
            SPAWN_INTERVAL_MIN,
            self._spawn_interval - SPAWN_SPEED_INCREASE,
        )

        return points, self.combo

    def register_miss(self, fruit: Fruit) -> None:
        """
        Called when a fruit exits the screen without being sliced.
        Decrements lives and potentially triggers GAME_OVER.
        """
        if fruit.sliced:
            return

        self.lives -= 1
        self.combo  = 0
        self.combo_timer = 0.0

        if self.lives <= 0:
            self.state = GameState.GAME_OVER

    # ── Internals ──────────────────────────────────────────────────────────────

    def _update_combo(self, dt: float) -> None:
        if self.combo_timer > 0:
            self.combo_timer -= dt
            if self.combo_timer <= 0:
                self.combo = 0

    def _update_spawner(self, dt: float) -> None:
        self._spawn_timer += dt
        if self._spawn_timer >= self._spawn_interval:
            self._spawn_timer = 0.0
            # Occasionally spawn 2 fruits at once for higher difficulty
            count = 2 if (self.total_cuts > 10 and random.random() < 0.25) else 1
            for _ in range(count):
                self.fruits.append(
                    spawn_fruit(self.screen_w, self.screen_h, self.images)
                )

    def _update_fruits(self, dt: float) -> None:
        alive = []
        for f in self.fruits:
            if f.sliced:
                # Already cut — skip (halves handled separately)
                continue
            f.update(dt)
            if f.is_offscreen(self.screen_w, self.screen_h):
                self.register_miss(f)
                if self.state == GameState.GAME_OVER:
                    return        # Stop immediately on game-over
            else:
                alive.append(f)
        self.fruits = alive

    def _update_halves(self, dt: float) -> None:
        alive = []
        for h in self.fruit_halves:
            h.update(dt)
            if not h.dead and not h.is_offscreen_half(self.screen_w, self.screen_h):
                alive.append(h)
        self.fruit_halves = alive

    # ── Convenience properties ─────────────────────────────────────────────────

    @property
    def combo_multiplier(self) -> int:
        return max(1, self.combo)

    @property
    def elapsed(self) -> float:
        """Seconds since game started."""
        return time.perf_counter() - self._game_start_time


# Patch FruitHalf with the off-screen helper (avoids circular import)
def _half_offscreen(self, sw: int, sh: int) -> bool:
    return (
        self.y > sh + self.radius + 100
        or self.x < -self.radius - 100
        or self.x > sw + self.radius + 100
    )

FruitHalf.is_offscreen_half = _half_offscreen
