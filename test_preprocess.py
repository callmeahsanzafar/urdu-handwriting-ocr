"""Smoke tests for preprocessing + CTC utilities. Run: python test_preprocess.py"""
import tempfile
from pathlib import Path

import numpy as np

from src.model import encode_text, greedy_ctc_decode
from src.preprocess import (binarize, normalize_crop, otsu_threshold,
                            preprocess_page, read_pgm, write_pgm)
from src.sample_data import generate_sample_page
from src.train import cer


def main() -> None:
    # Otsu separates a dark blob on light background.
    img = np.full((60, 120), 240, dtype=np.uint8)
    img[20:40, 30:90] = 20
    thr = otsu_threshold(img)
    ink, _ = binarize(img)
    assert 20 <= thr < 240 and ink[30, 60] and not ink[0, 0]

    # PGM round-trip (pure-Python path).
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.pgm"
        write_pgm(p, img)
        assert np.array_equal(read_pgm(p), img)

        # Sample page -> 3 lines segmented.
        info = generate_sample_page(Path(tmp) / "sample.png")
        from src.preprocess import load_grayscale
        result = preprocess_page(load_grayscale(info["path"]))
        assert len(result["lines"]) == 3, result["lines"]
        assert all(len(w) >= 1 for w in result["words"])
        crop = normalize_crop(result["gray"], result["lines"][0])
        assert crop.shape[0] == 64 and crop.dtype == np.float32

    # CTC encode/decode round-trip and CER sanity.
    text = "اردو"
    assert greedy_ctc_decode(encode_text(text)) == text
    assert greedy_ctc_decode([0, 1, 1, 0, 2]) != ""
    assert cer("اردو", "اردو") == 0.0
    assert 0.0 < cer("اردو", "ارد") <= 1.0
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
