"""Offline demo: sample page -> binarize -> segment lines/words -> crops.

Runs with only Pillow + NumPy.  It deliberately does NOT print a fake
transcription: without a trained checkpoint there is nothing honest to
recognise with.  If PyTorch and output/crnn_urdu.pt both exist, each
line crop is passed through the CRNN and the greedy CTC decoding is
shown (quality then depends entirely on your training data).

Usage:  python demo.py [--image path/to/page.png] [--out output]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.model import TORCH_AVAILABLE, URDU_CHARSET, greedy_ctc_decode
from src.preprocess import load_grayscale, normalize_crop, preprocess_page, save_grayscale
from src.sample_data import generate_sample_page


def recognise_line(gray, line_box, checkpoint: Path) -> str | None:
    if not (TORCH_AVAILABLE and checkpoint.exists()):
        return None
    import torch

    from src.model import build_model

    saved = torch.load(checkpoint, map_location="cpu")
    model = build_model(charset=saved.get("charset", URDU_CHARSET))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    img = normalize_crop(gray, line_box)
    with torch.no_grad():
        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
        indices = model(tensor).argmax(2).squeeze(1).tolist()
    return greedy_ctc_decode(indices, charset=saved.get("charset", URDU_CHARSET))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=None,
                        help="page image to process (default: generate sample)")
    parser.add_argument("--out", default="output")
    parser.add_argument("--checkpoint", default="output/crnn_urdu.pt")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("line_*.png"):  # avoid crops from earlier runs
        stale.unlink()

    if args.image:
        image_path, sample_info = Path(args.image), {"kind": "user-supplied image"}
    else:
        image_path = out / "sample_page.png"
        sample_info = generate_sample_page(image_path)
        print(f"Sample page: {image_path}  [{sample_info['kind']}]")
        for line in sample_info.get("lines", []):
            print(f"  sample line (ground truth of the rendering): {line}")

    gray = load_grayscale(image_path)
    result = preprocess_page(gray)
    print(f"\nImage {gray.shape[1]}x{gray.shape[0]}  "
          f"Otsu threshold={result['threshold']}  "
          f"ink ratio={result['ink_ratio']:.3f}")
    print(f"Lines found: {len(result['lines'])}")

    binary = ((~result["ink"]) * 255).astype("uint8")
    save_grayscale(out / "binarized.png", binary)

    summary = {"image": str(image_path), "sample": sample_info,
               "otsu_threshold": result["threshold"],
               "ink_ratio": round(result["ink_ratio"], 4), "lines": []}
    for li, (line, words) in enumerate(zip(result["lines"], result["words"]), 1):
        crop = result["gray"][line.y0:line.y1, line.x0:line.x1]
        save_grayscale(out / f"line_{li}.png", crop)
        normalised = normalize_crop(result["gray"], line)
        print(f"  line {li}: box={line.as_dict()}  words={len(words)}  "
              f"CRNN input shape={normalised.shape}")
        for wi, word in enumerate(words, 1):
            save_grayscale(out / f"line_{li}_word_{wi}.png",
                           result["gray"][word.y0:word.y1, word.x0:word.x1])
        text = recognise_line(result["gray"], line, Path(args.checkpoint))
        if text is None:
            print("    recognition: skipped (no trained checkpoint / PyTorch); "
                  "no transcription is claimed")
        else:
            print(f"    CRNN greedy decoding: {text}")
        summary["lines"].append({
            "box": line.as_dict(),
            "words_right_to_left": [w.as_dict() for w in words],
            "crnn_input_shape": list(normalised.shape),
            "recognised_text": text,
        })

    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote binarized page, line/word crops and summary.json to {out}/")


if __name__ == "__main__":
    main()
