"""
main.py
-------
Motion Fruit Ninja — Entry point.

Initialises the webcam, creates all subsystems, and runs the main game loop.

Controls
--------
  SPACE   : Start / Restart
  P       : Pause / Resume
  ESC     : Quit
  R       : Restart (from Game Over screen)
"""

import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ── Optional pygame mixer for sounds ──────────────────────────────────────────
try:
    import pygame
    pygame.mixer.pre_init(44100, -16, 1, 512)
    pygame.mixer.init()
    HAS_PYGAME = True
except Exception:
    HAS_PYGAME = False
    print("[WARN] Pygame mixer unavailable — game will run without sound.")

from collision import check_cut
from effects   import ParticleSystem, ComboText, SliceSpark, ScreenFlash
from fruit     import FRUIT_CONFIGS, FruitHalf
from game      import GameManager, GameState
from hand_tracker import HandTracker


# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR  = os.path.join(BASE_DIR,  "assets")
FRUITS_DIR  = os.path.join(ASSETS_DIR, "fruits")
SOUNDS_DIR  = os.path.join(ASSETS_DIR, "sounds")

# ── Visual tuning ──────────────────────────────────────────────────────────────
WINDOW_TITLE  = "Motion Fruit Ninja"
TARGET_FPS    = 60
BG_DARKEN     = 0.55     # how much to darken the webcam feed (0=black, 1=full)
HUD_COLOR     = (255, 255, 255)
HUD_FONT      = cv2.FONT_HERSHEY_DUPLEX
HEART_COLOR   = (60, 60, 230)    # BGR red for lives hearts
COMBO_COLORS  = [
    (255, 255, 255),   # 1x  white
    (100, 255, 120),   # 2x  green
    (80,  200, 255),   # 3x  cyan
    (60,  100, 255),   # 4x  blue
    (50,  50,  255),   # 5x+ purple
]


# ══════════════════════════════════════════════════════════════════════════════
# Asset loading
# ══════════════════════════════════════════════════════════════════════════════

def load_fruit_images() -> Dict[str, np.ndarray]:
    """
    Load BGRA PNGs from assets/fruits/.
    If a file is missing the game still runs (fallback circles are used).
    """
    images: Dict[str, np.ndarray] = {}
    for fruit_type in FRUIT_CONFIGS:
        path = os.path.join(FRUITS_DIR, f"{fruit_type}.png")
        if os.path.isfile(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                images[fruit_type] = img
                continue
        print(f"[WARN] Asset missing: {path} — using fallback.")
    return images


def load_sound(filename: str) -> Optional["pygame.mixer.Sound"]:
    """Load a sound file; return None on any error."""
    if not HAS_PYGAME:
        return None
    path = os.path.join(SOUNDS_DIR, filename)
    if not os.path.isfile(path):
        return None
    try:
        return pygame.mixer.Sound(path)
    except Exception as e:
        print(f"[WARN] Could not load {filename}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# HUD rendering helpers
# ══════════════════════════════════════════════════════════════════════════════

def _outlined_text(frame, text, pos, scale, color, thickness=2):
    """Draw text with black outline for legibility over any background."""
    font = HUD_FONT
    cv2.putText(frame, text, pos, font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, pos, font, scale, color,     thickness,     cv2.LINE_AA)


def draw_hud(
    frame:   np.ndarray,
    score:   int,
    lives:   int,
    combo:   int,
    fps:     float,
    elapsed: float,
) -> None:
    h, w = frame.shape[:2]

    # ── Score ──────────────────────────────────────────────────────────────────
    _outlined_text(frame, f"SCORE  {score:06d}", (20, 48), 1.1, HUD_COLOR)

    # ── FPS (top right) ────────────────────────────────────────────────────────
    fps_str = f"FPS {fps:.0f}"
    (tw, _), _ = cv2.getTextSize(fps_str, HUD_FONT, 0.7, 1)
    _outlined_text(frame, fps_str, (w - tw - 20, 35), 0.7, (180, 180, 180))

    # ── Lives (hearts) ─────────────────────────────────────────────────────────
    heart_x = 22
    for i in range(3):
        color = HEART_COLOR if i < lives else (60, 60, 60)
        _draw_heart(frame, heart_x + i * 36, h - 30, 12, color)

    # ── Combo ──────────────────────────────────────────────────────────────────
    if combo >= 2:
        idx      = min(combo - 1, len(COMBO_COLORS) - 1)
        c_color  = COMBO_COLORS[idx]
        pulse    = 1.0 + 0.15 * math.sin(elapsed * 8)
        _outlined_text(
            frame,
            f"x{combo} COMBO",
            (w // 2 - 80, 55),
            0.9 * pulse,
            c_color,
        )


def _draw_heart(frame, cx, cy, r, color):
    """Draw a simple heart shape using two circles + a triangle."""
    # Two upper lobes
    cv2.circle(frame, (cx - r // 2, cy - r // 3), r // 2, color, -1)
    cv2.circle(frame, (cx + r // 2, cy - r // 3), r // 2, color, -1)
    # Lower triangle
    pts = np.array([
        [cx - r, cy - r // 4],
        [cx + r, cy - r // 4],
        [cx,     cy + r],
    ], dtype=np.int32)
    cv2.fillPoly(frame, [pts], color)


# ══════════════════════════════════════════════════════════════════════════════
# Overlay screens (menu / pause / game-over)
# ══════════════════════════════════════════════════════════════════════════════

def _semi_overlay(frame, alpha=0.55, color=(10, 10, 30)):
    """Darken frame with a semi-transparent coloured veil."""
    overlay = np.full_like(frame, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_menu(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    _semi_overlay(frame, alpha=0.60, color=(10, 10, 40))

    # Title
    title = "MOTION FRUIT NINJA"
    (tw, th), _ = cv2.getTextSize(title, HUD_FONT, 1.8, 3)
    _outlined_text(frame, title, ((w - tw) // 2, h // 3), 1.8, (80, 220, 255), 3)

    sub = "Raise your hand — flick finger to slash!"
    (sw, _), _ = cv2.getTextSize(sub, HUD_FONT, 0.75, 2)
    _outlined_text(frame, sub, ((w - sw) // 2, h // 3 + 60), 0.75, (200, 200, 200))

    prompt = "Press  SPACE  to Start"
    (pw, _), _ = cv2.getTextSize(prompt, HUD_FONT, 1.0, 2)
    # Pulsing effect using time
    pulse_alpha = int(180 + 75 * math.sin(time.perf_counter() * 2.5))
    col = (pulse_alpha, pulse_alpha, 255)
    _outlined_text(frame, prompt, ((w - pw) // 2, h * 2 // 3), 1.0, col, 2)

    tip = "ESC = Quit    P = Pause"
    (tstw, _), _ = cv2.getTextSize(tip, HUD_FONT, 0.60, 1)
    _outlined_text(frame, tip, ((w - tstw) // 2, h - 30), 0.60, (140, 140, 140), 1)


def draw_pause(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    _semi_overlay(frame, alpha=0.50, color=(5, 30, 5))

    msg = "PAUSED"
    (tw, th), _ = cv2.getTextSize(msg, HUD_FONT, 2.5, 3)
    _outlined_text(frame, msg, ((w - tw) // 2, h // 2 - 20), 2.5, (80, 255, 120), 3)

    sub = "Press  P  to Resume"
    (sw, _), _ = cv2.getTextSize(sub, HUD_FONT, 0.9, 2)
    _outlined_text(frame, sub, ((w - sw) // 2, h // 2 + 50), 0.9, (200, 200, 200))


def draw_game_over(
    frame:      np.ndarray,
    score:      int,
    high_score: int,
) -> None:
    h, w = frame.shape[:2]
    _semi_overlay(frame, alpha=0.65, color=(30, 5, 5))

    title = "GAME OVER"
    (tw, _), _ = cv2.getTextSize(title, HUD_FONT, 2.2, 3)
    _outlined_text(frame, title, ((w - tw) // 2, h // 3), 2.2, (50, 50, 255), 3)

    score_str = f"Score:  {score}"
    (sw, _), _ = cv2.getTextSize(score_str, HUD_FONT, 1.1, 2)
    _outlined_text(frame, score_str, ((w - sw) // 2, h // 3 + 70), 1.1, (255, 255, 255))

    hs_str = f"Best:   {high_score}"
    (hw, _), _ = cv2.getTextSize(hs_str, HUD_FONT, 0.9, 2)
    _outlined_text(frame, hs_str, ((w - hw) // 2, h // 3 + 115), 0.9, (80, 220, 255))

    restart = "Press  SPACE  or  R  to Play Again"
    (rw, _), _ = cv2.getTextSize(restart, HUD_FONT, 0.80, 2)
    pulse = int(180 + 75 * math.sin(time.perf_counter() * 2.5))
    _outlined_text(
        frame, restart, ((w - rw) // 2, h * 2 // 3), 0.80, (pulse, pulse, 255), 2
    )


# ══════════════════════════════════════════════════════════════════════════════
# Main game loop
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── Webcam ─────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Please connect a camera and retry.")
        sys.exit(1)

    # Request 640×480 at 60 fps (camera firmware will pick closest mode)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          60)

    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        print("[ERROR] Failed to read from webcam.")
        cap.release()
        sys.exit(1)

    SCREEN_W = test_frame.shape[1]
    SCREEN_H = test_frame.shape[0]

    # ── Generate assets if missing ─────────────────────────────────────────────
    fruits_exist = all(
        os.path.isfile(os.path.join(FRUITS_DIR, f"{t}.png"))
        for t in ("apple", "orange", "watermelon", "banana")
    )
    sounds_exist = all(
        os.path.isfile(os.path.join(SOUNDS_DIR, f))
        for f in ("slice.wav", "miss.wav", "combo.wav")
    )
    if not fruits_exist or not sounds_exist:
        print("[INFO] Generating missing assets …")
        try:
            from generate_assets import generate_fruit_images, generate_sounds
            if not fruits_exist:
                generate_fruit_images()
            if not sounds_exist:
                generate_sounds()
        except Exception as e:
            print(f"[WARN] Asset generation failed: {e}")

    # ── Load assets ────────────────────────────────────────────────────────────
    images        = load_fruit_images()
    snd_slice     = load_sound("slice.wav")
    snd_miss      = load_sound("miss.wav")
    snd_combo     = load_sound("combo.wav")

    def play(snd):
        if snd and HAS_PYGAME:
            try:
                snd.play()
            except Exception:
                pass

    # ── Subsystems ─────────────────────────────────────────────────────────────
    tracker  = HandTracker()
    gm       = GameManager(SCREEN_W, SCREEN_H, images)
    particles = ParticleSystem()

    active_combo_texts: List[ComboText] = []
    active_sparks:      List[SliceSpark] = []
    active_flashes:     List[ScreenFlash] = []

    # ── Timing ─────────────────────────────────────────────────────────────────
    prev_time = time.perf_counter()
    fps_acc   = 0.0
    fps_count = 0
    display_fps = 60.0

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, SCREEN_W, SCREEN_H)

    print(f"\n{'='*50}")
    print("  MOTION FRUIT NINJA  |  Press SPACE to start")
    print(f"{'='*50}\n")

    # ── Game loop ──────────────────────────────────────────────────────────────
    while True:
        # -- Timing ------------------------------------------------------------
        now = time.perf_counter()
        dt  = min(now - prev_time, 0.05)   # cap delta to avoid spiral-of-death
        prev_time = now

        fps_acc   += 1.0 / max(dt, 1e-5)
        fps_count += 1
        if fps_count >= 20:
            display_fps = fps_acc / fps_count
            fps_acc = fps_count = 0

        # -- Camera frame ------------------------------------------------------
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Frame drop — skipping.")
            continue

        frame = cv2.flip(frame, 1)   # mirror so it feels like a mirror

        # -- Hand tracking (always running for visual feedback) ---------------
        finger_pos = tracker.process(frame)
        trail      = tracker.get_trail_list()
        velocity   = tracker.velocity

        # -- Darken background when playing ------------------------------------
        if gm.state == GameState.PLAYING:
            dark = np.zeros_like(frame, dtype=np.uint8)
            cv2.addWeighted(dark, 1 - BG_DARKEN, frame, BG_DARKEN, 0, frame)

        # -- Game update -------------------------------------------------------
        if gm.state == GameState.PLAYING:
            prev_lives = gm.lives
            gm.update(dt)

            # Detect life loss (fruit missed between updates)
            if gm.lives < prev_lives:
                play(snd_miss)
                active_flashes.append(ScreenFlash((0, 0, 180), duration=0.3))

            # ── Collision detection ───────────────────────────────────────────
            if len(trail) >= 2 and tracker.is_detected:
                for fruit in list(gm.fruits):
                    if fruit.sliced:
                        continue
                    hit = check_cut(
                        trail,
                        (fruit.x, fruit.y),
                        fruit.radius,
                        velocity,
                    )
                    if hit:
                        points, combo = gm.register_cut(fruit)
                        play(snd_slice)

                        # Trail direction for half scatter
                        dx = trail[0][0] - trail[1][0]
                        dy = trail[0][1] - trail[1][1]
                        mag = math.hypot(dx, dy) or 1.0
                        trail_dir = (dx / mag, dy / mag)

                        # Spawn halves
                        halves = fruit.make_halves(trail_dir, images)
                        gm.fruit_halves.extend(halves)

                        # Particles
                        cfg_color = fruit.color
                        particles.emit_juice((fruit.x, fruit.y), cfg_color)

                        # Slice spark
                        if len(trail) >= 2:
                            active_sparks.append(
                                SliceSpark(trail[1], trail[0], duration=0.14)
                            )

                        # Combo text
                        if combo >= 2:
                            play(snd_combo)
                            label = (
                                f"x{combo} COMBO!" if combo < 6
                                else f"ULTRA x{combo}!"
                            )
                            idx = min(combo - 1, len(COMBO_COLORS) - 1)
                            active_combo_texts.append(
                                ComboText(
                                    label,
                                    (int(fruit.x), int(fruit.y) - 30),
                                    color=COMBO_COLORS[idx],
                                    scale=1.0 + combo * 0.08,
                                )
                            )
                        elif combo == 1 and points > 10:
                            active_combo_texts.append(
                                ComboText(
                                    f"+{points}",
                                    (int(fruit.x), int(fruit.y) - 20),
                                    color=(200, 255, 200),
                                    scale=0.85,
                                )
                            )

            # Remove sliced fruits from main list (keep unsliced)
            gm.fruits = [f for f in gm.fruits if not f.sliced]

        # ── Drawing order ──────────────────────────────────────────────────────

        # Screen flashes first (behind everything)
        for sf in active_flashes:
            sf.update(dt)
            sf.draw(frame)
        active_flashes = [sf for sf in active_flashes if not sf.dead]

        if gm.state in (GameState.PLAYING, GameState.PAUSED):
            # Fruit halves
            for half in gm.fruit_halves:
                half.draw(frame)

            # Fruits
            for f in gm.fruits:
                f.draw(frame)

        # Particles
        particles.update_draw(frame, dt)

        # Sparks
        for sp in active_sparks:
            sp.update(dt)
            sp.draw(frame)
        active_sparks = [sp for sp in active_sparks if not sp.dead]

        # Hand trail (drawn after fruits so it's always visible)
        tracker.draw_trail(frame)

        # Floating combo texts
        for ct in active_combo_texts:
            ct.update(dt)
            ct.draw(frame)
        active_combo_texts = [ct for ct in active_combo_texts if not ct.dead]

        # HUD
        if gm.state in (GameState.PLAYING, GameState.PAUSED):
            draw_hud(frame, gm.score, gm.lives, gm.combo, display_fps, gm.elapsed)

        # State overlays
        if gm.state == GameState.MENU:
            draw_menu(frame)
        elif gm.state == GameState.PAUSED:
            draw_pause(frame)
        elif gm.state == GameState.GAME_OVER:
            draw_game_over(frame, gm.score, gm.high_score)

        # -- Display -----------------------------------------------------------
        cv2.imshow(WINDOW_TITLE, frame)

        # -- Key handling (non-blocking 1 ms poll) ----------------------------
        key = cv2.waitKey(1) & 0xFF

        if key == 27:   # ESC — quit
            break

        elif key in (ord(' '), ord('r'), ord('R')):
            if gm.state in (GameState.MENU, GameState.GAME_OVER):
                particles.clear()
                active_combo_texts.clear()
                active_sparks.clear()
                active_flashes.clear()
                gm.start()

        elif key in (ord('p'), ord('P')):
            gm.toggle_pause()

    # ── Cleanup ────────────────────────────────────────────────────────────────
    print("\nShutting down …")
    tracker.release()
    cap.release()
    cv2.destroyAllWindows()
    if HAS_PYGAME:
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
