"""
generate_assets.py
------------------
Run once to create all required game assets:
  * assets/fruits/  — apple.png, orange.png, watermelon.png, banana.png
  * assets/sounds/  — slice.wav, miss.wav, combo.wav

Uses only Pillow (PIL) for images and numpy + scipy for sounds.
No external downloads.  Safe to re-run (overwrites existing files).
"""

import math
import os
import struct
import wave

import numpy as np

# ── Try to import Pillow ───────────────────────────────────────────────────────
try:
    from PIL import Image, ImageDraw, ImageFilter
    HAS_PILLOW = True
except ImportError:
    HAS_PILLOW = False
    print("[WARN] Pillow not found — fruit images will use built-in OpenCV fallback.")


# ── Directory setup ────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
FRUITS_DIR  = os.path.join(SCRIPT_DIR, "assets", "fruits")
SOUNDS_DIR  = os.path.join(SCRIPT_DIR, "assets", "sounds")
FONTS_DIR   = os.path.join(SCRIPT_DIR, "assets", "fonts")

for d in (FRUITS_DIR, SOUNDS_DIR, FONTS_DIR):
    os.makedirs(d, exist_ok=True)


# ── Image generation ───────────────────────────────────────────────────────────

def _save_png(img: "Image.Image", name: str) -> None:
    path = os.path.join(FRUITS_DIR, name)
    img.save(path, "PNG")
    print(f"  [OK] {path}")


def _radial_gradient(draw, cx, cy, r, color_center, color_edge, steps=60):
    """Fill a circle with a radial gradient."""
    for i in range(steps, 0, -1):
        ratio = i / steps
        rc = int(color_center[0] * ratio + color_edge[0] * (1 - ratio))
        gc = int(color_center[1] * ratio + color_edge[1] * (1 - ratio))
        bc = int(color_center[2] * ratio + color_edge[2] * (1 - ratio))
        ri = int(r * ratio)
        draw.ellipse(
            [cx - ri, cy - ri, cx + ri, cy + ri],
            fill=(rc, gc, bc, 255),
        )


def make_apple(size=96) -> "Image.Image":
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d   = ImageDraw.Draw(img)
    cx, cy, r = size // 2, size // 2 + 4, size // 2 - 6

    _radial_gradient(d, cx, cy, r,
                     color_center=(220, 50, 50),
                     color_edge=(140, 10, 10))

    # Highlight
    hx, hy = cx - r // 3, cy - r // 3
    d.ellipse([hx - 8, hy - 8, hx + 8, hy + 8], fill=(255, 180, 180, 160))

    # Stem
    d.rectangle([cx - 2, cy - r - 10, cx + 2, cy - r], fill=(80, 40, 10, 255))

    # Leaf
    leaf = [(cx + 2, cy - r - 4), (cx + 14, cy - r - 12), (cx + 10, cy - r + 2)]
    d.polygon(leaf, fill=(40, 140, 30, 255))

    return img.filter(ImageFilter.SMOOTH)


def make_orange(size=96) -> "Image.Image":
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d   = ImageDraw.Draw(img)
    cx, cy, r = size // 2, size // 2, size // 2 - 4

    _radial_gradient(d, cx, cy, r,
                     color_center=(255, 175, 30),
                     color_edge=(210, 100, 10))

    # Peel texture lines
    for ang in range(0, 360, 45):
        rad = math.radians(ang)
        x1  = cx + int(r * 0.2 * math.cos(rad))
        y1  = cy + int(r * 0.2 * math.sin(rad))
        x2  = cx + int(r * 0.85 * math.cos(rad))
        y2  = cy + int(r * 0.85 * math.sin(rad))
        d.line([x1, y1, x2, y2], fill=(180, 80, 10, 80), width=1)

    # Highlight
    hx, hy = cx - r // 3, cy - r // 3
    d.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill=(255, 230, 160, 140))

    # Navel
    d.ellipse([cx - 5, cy + r - 12, cx + 5, cy + r - 2], fill=(180, 80, 20, 180))

    return img.filter(ImageFilter.SMOOTH)


def make_watermelon(size=96) -> "Image.Image":
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d   = ImageDraw.Draw(img)
    cx, cy, r = size // 2, size // 2, size // 2 - 4

    # Green rind — full circle
    _radial_gradient(d, cx, cy, r,
                     color_center=(60, 190, 60),
                     color_edge=(20, 100, 20))

    # Dark green stripes
    for ang in range(0, 180, 30):
        rad = math.radians(ang)
        x1  = cx - int(r * math.cos(rad))
        y1  = cy - int(r * math.sin(rad))
        x2  = cx + int(r * math.cos(rad))
        y2  = cy + int(r * math.sin(rad))
        d.line([x1, y1, x2, y2], fill=(10, 60, 10, 120), width=3)

    # Red inner flesh (top half appearance)
    inner_r = int(r * 0.70)
    d.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
              fill=(210, 50, 50, 230))

    # Seeds
    for _ in range(6):
        sx = cx + int(inner_r * 0.5 * math.cos(math.radians(_ * 60)))
        sy = cy + int(inner_r * 0.5 * math.sin(math.radians(_ * 60)))
        d.ellipse([sx - 3, sy - 5, sx + 3, sy + 5], fill=(20, 10, 10, 220))

    return img.filter(ImageFilter.SMOOTH)


def make_banana(size=96) -> "Image.Image":
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d   = ImageDraw.Draw(img)

    # Banana is a curved shape — approximate with a thick arc
    cx, cy = size // 2, size // 2

    # Draw banana body as a crescent using two offset ellipses
    body_color = (240, 220, 30, 255)
    outer_r = size // 2 - 6

    # Main yellow ellipse
    d.ellipse([cx - outer_r, cy - outer_r + 8,
               cx + outer_r, cy + outer_r + 8], fill=body_color)

    # Cut out inner portion to form banana curve
    inner_color = (0, 0, 0, 0)
    inner_r = int(outer_r * 0.68)
    d.ellipse([cx - inner_r + 6, cy - inner_r + 14,
               cx + inner_r + 6, cy + inner_r + 14], fill=inner_color)

    # Tip dots
    tip_color = (180, 140, 10, 255)
    d.ellipse([cx - outer_r, cy + 2, cx - outer_r + 10, cy + 14], fill=tip_color)
    d.ellipse([cx + outer_r - 10, cy - 8, cx + outer_r, cy + 4], fill=tip_color)

    return img.filter(ImageFilter.SMOOTH)


def generate_fruit_images() -> None:
    if not HAS_PILLOW:
        print("[SKIP] Pillow not available — skipping image generation.")
        return

    print("\n[Generating fruit images]")
    _save_png(make_apple(),      "apple.png")
    _save_png(make_orange(),     "orange.png")
    _save_png(make_watermelon(), "watermelon.png")
    _save_png(make_banana(),     "banana.png")


# ── Sound generation ───────────────────────────────────────────────────────────

def _write_wav(filename: str, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Save a 16-bit mono WAV file from a float32 numpy array."""
    path = os.path.join(SOUNDS_DIR, filename)
    # Normalise and convert to 16-bit PCM
    peak = np.max(np.abs(samples))
    if peak > 0:
        samples = samples / peak
    pcm = (samples * 32767).astype(np.int16)

    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    print(f"  [OK] {path}")


def _sine(freq, duration, sr=44100, fade=0.01):
    t   = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig = np.sin(2 * np.pi * freq * t)
    # Fade in / out to avoid clicks
    fade_n = int(sr * fade)
    if fade_n > 0 and len(sig) > 2 * fade_n:
        sig[:fade_n]  *= np.linspace(0, 1, fade_n)
        sig[-fade_n:] *= np.linspace(1, 0, fade_n)
    return sig


def generate_slice_sound(sr=44100) -> np.ndarray:
    """Sharp high-pitched 'swoosh' + short noise burst."""
    dur  = 0.18
    t    = np.linspace(0, dur, int(sr * dur), endpoint=False)

    # Swept sine (high → low)
    freq = 900 * np.exp(-8 * t)
    sig  = np.sin(2 * np.pi * freq * t)

    # Short white noise attack
    noise_len = int(sr * 0.04)
    noise     = np.random.randn(noise_len) * 0.4
    sig[:noise_len] += noise

    # Exponential amplitude envelope
    env = np.exp(-18 * t)
    return sig * env


def generate_miss_sound(sr=44100) -> np.ndarray:
    """Low thud / miss tone."""
    dur = 0.30
    t   = np.linspace(0, dur, int(sr * dur), endpoint=False)
    sig = _sine(140, dur, sr) * 0.7 + _sine(110, dur, sr) * 0.3
    env = np.exp(-9 * t)
    return sig * env


def generate_combo_sound(sr=44100) -> np.ndarray:
    """Ascending arpeggio for combo."""
    notes = [523, 659, 784, 1047]   # C5 E5 G5 C6
    seg   = 0.10
    parts = []
    for freq in notes:
        t   = np.linspace(0, seg, int(sr * seg), endpoint=False)
        s   = np.sin(2 * np.pi * freq * t)
        env = np.exp(-12 * t)
        parts.append(s * env)
    return np.concatenate(parts)


def generate_sounds() -> None:
    print("\n[Generating sounds]")
    _write_wav("slice.wav", generate_slice_sound())
    _write_wav("miss.wav",  generate_miss_sound())
    _write_wav("combo.wav", generate_combo_sound())


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    generate_fruit_images()
    generate_sounds()
    print("\nAll assets generated successfully!")
