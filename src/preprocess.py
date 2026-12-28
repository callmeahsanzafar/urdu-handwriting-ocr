"""Image preprocessing for Urdu handwriting OCR.

Pipeline: grayscale -> Otsu binarization -> (optional) median denoise ->
horizontal-projection line segmentation -> vertical-projection word
segmentation inside each line -> height-normalized word crops.

Only Pillow + NumPy are required.  A pure-Python PGM reader/writer is
included so a grayscale image can still be loaded/saved on a machine
without Pillow (the NumPy steps still need NumPy).

Honest limits
-------------
* Projection-profile segmentation assumes roughly horizontal, well
  separated lines.  Urdu Nastaliq is cursive and slanted: words in a
  line overlap vertically, and diacritics/dots sit above and below the
  baseline, so line/word boxes from projections are approximate.
* This module does NOT recognise text.  Recognition is the CRNN in
  ``model.py`` and requires training data + PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- PGM (pure python fallback)
def read_pgm(path: str | Path) -> np.ndarray:
    """Read a binary (P5) or ASCII (P2) PGM file without Pillow."""
    data = Path(path).read_bytes()
    tokens, idx = [], 0
    while len(tokens) < 4:  # magic, width, height, maxval
        while idx < len(data) and chr(data[idx]) in " \t\r\n":
            idx += 1
        if data[idx:idx + 1] == b"#":
            while idx < len(data) and data[idx] not in (10, 13):
                idx += 1
            continue
        start = idx
        while idx < len(data) and chr(data[idx]) not in " \t\r\n":
            idx += 1
        tokens.append(data[start:idx].decode("ascii"))
    magic, width, height, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    idx += 1  # single whitespace after header
    if magic == "P5":
        arr = np.frombuffer(data[idx:idx + width * height], dtype=np.uint8).copy()
    elif magic == "P2":
        arr = np.array(data[idx:].split(), dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported PGM magic: {magic!r} (expected P2 or P5)")
    if arr.size != width * height:
        raise ValueError("PGM pixel count does not match header dimensions")
    arr = arr.reshape(height, width)
    if maxval != 255:
        arr = (arr.astype(np.float64) * 255.0 / maxval).astype(np.uint8)
    return arr


def write_pgm(path: str | Path, gray: np.ndarray) -> None:
    """Write a grayscale array as binary PGM without Pillow."""
    gray = np.asarray(gray, dtype=np.uint8)
    h, w = gray.shape
    Path(path).write_bytes(f"P5\n{w} {h}\n255\n".encode("ascii") + gray.tobytes())


# ---------------------------------------------------------------- loading / binarization
def load_grayscale(path: str | Path) -> np.ndarray:
    """Load an image as a 2-D uint8 grayscale array (Pillow, else PGM)."""
    path = Path(path)
    if path.suffix.lower() == ".pgm":
        return read_pgm(path)
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Pillow is required for non-PGM images: pip install Pillow "
            "(or convert the image to .pgm first)"
        ) from exc
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def save_grayscale(path: str | Path, gray: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".pgm":
        write_pgm(path, gray)
        return
    from PIL import Image

    Image.fromarray(np.asarray(gray, dtype=np.uint8)).save(path)


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's global threshold (0-255) computed from the histogram."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    prob = hist / total
    omega = np.cumsum(prob)
    levels = np.arange(256, dtype=np.float64)
    mu = np.cumsum(prob * levels)
    mu_total = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.where(denom > 0, (mu_total * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0.0)
    return int(np.argmax(between))


def binarize(gray: np.ndarray, threshold: int | None = None) -> tuple[np.ndarray, int]:
    """Return (ink_mask, threshold). ink_mask is bool, True = ink (dark)."""
    thr = otsu_threshold(gray) if threshold is None else int(threshold)
    return gray <= thr, thr


def median_denoise(gray: np.ndarray) -> np.ndarray:
    """3x3 median filter (NumPy only; O(H*W) with a small constant)."""
    padded = np.pad(gray, 1, mode="edge")
    windows = np.stack(
        [padded[dy:dy + gray.shape[0], dx:dx + gray.shape[1]]
         for dy in range(3) for dx in range(3)]
    )
    return np.median(windows, axis=0).astype(np.uint8)


# ---------------------------------------------------------------- segmentation
@dataclass
class Box:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1,
                "width": self.width, "height": self.height}


def _runs(mask_1d: np.ndarray, min_len: int, merge_gap: int) -> list[tuple[int, int]]:
    """Contiguous True runs, merging gaps <= merge_gap, dropping short runs."""
    runs: list[list[int]] = []
    start = None
    for i, value in enumerate(mask_1d):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(mask_1d)])
    merged: list[list[int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    return [(a, b) for a, b in merged if b - a >= min_len]


def segment_lines(ink: np.ndarray, min_height: int = 8, merge_gap: int = 6,
                  pad: int = 4) -> list[Box]:
    """Split a page into text lines by horizontal projection profile."""
    row_has_ink = ink.any(axis=1)
    boxes = []
    for y0, y1 in _runs(row_has_ink, min_len=min_height, merge_gap=merge_gap):
        cols = np.where(ink[y0:y1].any(axis=0))[0]
        if cols.size == 0:
            continue
        boxes.append(Box(
            x0=max(0, int(cols[0]) - pad), y0=max(0, y0 - pad),
            x1=min(ink.shape[1], int(cols[-1]) + 1 + pad),
            y1=min(ink.shape[0], y1 + pad),
        ))
    return boxes


def segment_words(ink: np.ndarray, line: Box, min_width: int = 6,
                  merge_gap: int = 5, pad: int = 3) -> list[Box]:
    """Split one line into word-like boxes by vertical projection.

    Boxes are returned in reading order for Urdu: right to left.
    ``merge_gap`` joins letter groups separated by small gaps; Urdu
    words contain internal gaps (non-joining letters), so this is a
    heuristic, not a true word segmentation.
    """
    strip = ink[line.y0:line.y1, line.x0:line.x1]
    col_has_ink = strip.any(axis=0)
    boxes = []
    for x0, x1 in _runs(col_has_ink, min_len=min_width, merge_gap=merge_gap):
        rows = np.where(strip[:, x0:x1].any(axis=1))[0]
        if rows.size == 0:
            continue
        boxes.append(Box(
            x0=max(0, line.x0 + x0 - pad),
            y0=max(0, line.y0 + int(rows[0]) - pad),
            x1=min(ink.shape[1], line.x0 + x1 + pad),
            y1=min(ink.shape[0], line.y0 + int(rows[-1]) + 1 + pad),
        ))
    boxes.sort(key=lambda b: b.x0, reverse=True)  # Urdu reads right -> left
    return boxes


def normalize_crop(gray: np.ndarray, box: Box, target_height: int = 64) -> np.ndarray:
    """Crop a box and resize to a fixed height, keeping aspect ratio.

    Returns a float32 array in [0, 1] with ink dark (0) on white (1),
    the usual CRNN input convention.  Width is capped at 512 px.
    """
    crop = gray[box.y0:box.y1, box.x0:box.x1]
    if crop.size == 0:
        raise ValueError(f"Empty crop for box {box}")
    scale = target_height / crop.shape[0]
    new_w = max(8, min(512, int(round(crop.shape[1] * scale))))
    # Nearest-neighbour resize in NumPy (no Pillow dependency here).
    ys = (np.arange(target_height) / scale).astype(int).clip(0, crop.shape[0] - 1)
    xs = (np.linspace(0, crop.shape[1] - 1, new_w)).astype(int)
    resized = crop[np.ix_(ys, xs)]
    return (resized.astype(np.float32) / 255.0)


def preprocess_page(gray: np.ndarray, denoise: bool = True) -> dict:
    """Full page pipeline. Returns threshold, ink mask, lines, words/line."""
    if denoise:
        gray = median_denoise(gray)
    ink, thr = binarize(gray)
    lines = segment_lines(ink)
    words = [segment_words(ink, line) for line in lines]
    return {"gray": gray, "ink": ink, "threshold": thr,
            "ink_ratio": float(ink.mean()), "lines": lines, "words": words}
