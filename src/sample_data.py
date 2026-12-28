"""Generate SAMPLE Urdu text images for the preprocessing demo.

These are *printed-style* renderings from a system Arabic-script font
(Noto Naskh Arabic when present) with light noise added.  They are NOT
handwriting and must not be used to claim handwriting-OCR accuracy.
Their only job is to exercise binarization + line/word segmentation
offline.  If no Arabic-script font is found, synthetic stroke patterns
(labelled as such) are drawn instead so the demo still runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Short, common Urdu sentences used only as sample renderings.
SAMPLE_LINES = [
    "اردو زبان پاکستان کی قومی زبان ہے",
    "علم حاصل کرنا ہر انسان کا حق ہے",
    "محنت کامیابی کی کنجی ہے",
]

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
]


def find_font() -> str | None:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def _stroke_pattern_page(width: int = 900, height: int = 420, seed: int = 7) -> np.ndarray:
    """Fallback: cursive-like synthetic strokes (NOT Urdu text)."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 255, dtype=np.uint8)
    for line in range(3):
        y_base = 90 + line * 120
        x = width - 60
        while x > 120:  # right to left, like Urdu
            word_w = int(rng.integers(60, 130))
            xs = np.arange(x - word_w, x)
            ys = y_base + (18 * np.sin(xs / 14.0)).astype(int) + rng.integers(-3, 4, size=len(xs))
            for xx, yy in zip(xs, ys):
                img[max(0, yy - 2):yy + 3, xx] = 30
            # dots above/below, mimicking Urdu diacritic dots
            for _ in range(3):
                dx, dy = int(rng.integers(x - word_w, x)), y_base + int(rng.choice([-34, 34]))
                img[dy - 3:dy + 4, dx - 3:dx + 4] = 30
            x -= word_w + 45
    return img


def generate_sample_page(path: str | Path, seed: int = 42) -> dict:
    """Write a sample page image; return metadata describing what it is."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    font_path = find_font()
    rng = np.random.default_rng(seed)

    if font_path is None:
        gray = _stroke_pattern_page()
        kind = "synthetic stroke patterns (no Arabic-script font found; NOT Urdu text)"
        lines = []
    else:
        from PIL import Image, ImageDraw, ImageFont, features

        width, height = 1000, 460
        img = Image.new("L", (width, height), color=255)
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(font_path, size=44)
        # Pillow shapes Arabic script correctly only with libraqm.
        shaping = bool(features.check("raqm"))
        for i, line in enumerate(SAMPLE_LINES):
            y = 60 + i * 130
            if shaping:
                draw.text((width - 60, y), line, font=font, fill=20,
                          anchor="ra", direction="rtl", language="ur")
            else:  # unshaped fallback: still exercises segmentation only
                draw.text((width - 60, y), line, font=font, fill=20, anchor="ra")
        gray = np.asarray(img, dtype=np.uint8)
        kind = (f"printed-style sample rendered with {Path(font_path).name} "
                f"(raqm shaping={'on' if shaping else 'OFF'}); NOT handwriting")
        lines = list(SAMPLE_LINES)

    # Light salt noise + slight grey background so Otsu has real work to do.
    noisy = gray.astype(np.float64)
    noisy = np.where(noisy > 200, 242.0, noisy)
    salt = rng.random(noisy.shape) < 0.0015
    noisy[salt] = 90.0
    gray = noisy.clip(0, 255).astype(np.uint8)

    if path.suffix.lower() == ".pgm":
        from src.preprocess import write_pgm

        write_pgm(path, gray)
    else:
        from PIL import Image

        Image.fromarray(gray).save(path)
    return {"path": str(path), "kind": kind, "lines": lines,
            "width": int(gray.shape[1]), "height": int(gray.shape[0])}
