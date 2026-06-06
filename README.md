# Motion Fruit Ninja 🍉

A real-time **Fruit Ninja**-style game controlled entirely by your webcam.
Hold your hand in front of the camera and flick your index finger to slash fruits!

---

## Requirements

| Component | Version |
|-----------|---------|
| Python | 3.11 or 3.12 |
| OpenCV | ≥ 4.8 |
| MediaPipe | ≥ 0.10.9 |
| NumPy | ≥ 1.24 |
| Pygame | ≥ 2.5 |
| Pillow | ≥ 10.0 |

---

## Installation

### 1 — Clone / download the project

```bash
# If you have the folder already, just navigate to it:
cd path/to/cut_fruit
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note (Windows):** If `mediapipe` fails to install, ensure you have
> Visual C++ Redistributable installed and are running Python 3.11/3.12.

### 4 — Run the game

```bash
python main.py
```

Assets (fruit images + sounds) are **generated automatically** on the first
launch. You will see log lines like `[OK] assets/fruits/apple.png` in the
console.

---

## Controls

| Key | Action |
|-----|--------|
| `SPACE` | Start game / Restart after Game Over |
| `P` | Pause / Resume |
| `R` | Restart (from Game Over screen) |
| `ESC` | Quit |

---

## How to Play

1. Make sure your webcam is connected and no other application is using it.
2. Press **SPACE** to start.
3. **Raise your hand** in front of the camera — a coloured trail follows your index finger tip.
4. **Flick quickly** through a fruit to slice it.  
   Slow movement intentionally does **not** cut (velocity threshold enforced).
5. **Don't miss 3 fruits** or the game ends.
6. Chain cuts within **1.8 seconds** for combo bonuses.

---

## Project Structure

```
cut_fruit/
├── main.py              # Entry point & render loop
├── game.py              # State machine, score, spawner
├── hand_tracker.py      # MediaPipe Hands wrapper
├── fruit.py             # Fruit & FruitHalf physics
├── collision.py         # Line-circle intersection
├── effects.py           # Particles, combo text, sparks
├── generate_assets.py   # One-time asset generator (auto-called)
├── assets/
│   ├── fruits/          # apple.png … banana.png
│   ├── sounds/          # slice.wav, miss.wav, combo.wav
│   └── fonts/           # (reserved for custom fonts)
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Cannot open webcam` | Check Device Manager; ensure no other app uses the camera |
| `mediapipe` import error | `pip install mediapipe --upgrade` |
| Low FPS | Lower webcam resolution in `main.py` (`CAP_PROP_FRAME_WIDTH` → 320) |
| No sound | Pygame mixer requires a sound device; game still works without audio |
| Fruits not detected | Ensure `assets/fruits/*.png` exist; run `python generate_assets.py` manually |

---

## Performance Tips

* The game targets **30–60 FPS**.
* If FPS drops below 25, set `BG_DARKEN = 0.7` in `main.py` (skips an alpha blend pass).
* For very old CPUs, set `TRAIL_MAX_LEN = 6` in `hand_tracker.py`.

---

## License

MIT — free to use, modify, and distribute.
