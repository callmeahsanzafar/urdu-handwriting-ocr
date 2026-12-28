"""Train the CRNN with CTC loss (requires PyTorch + a real dataset).

Expected dataset layout (see data/README.md):

    data/train/images/*.png     line or word images
    data/train/labels.tsv       filename<TAB>urdu text   (one per line)
    data/val/images/*.png
    data/val/labels.tsv

Usage:
    python -m src.train --data data --epochs 50 --batch-size 32
    python -m src.train --check          # verify setup without training

Without PyTorch, --check still validates the dataset layout and then
explains what to install.  No accuracy is promised: results depend on
dataset size/quality, writer diversity and training time.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.model import TORCH_AVAILABLE, URDU_CHARSET, encode_text
from src.preprocess import load_grayscale, normalize_crop, Box


def read_labels(split_dir: Path) -> list[tuple[Path, str]]:
    label_file = split_dir / "labels.tsv"
    if not label_file.exists():
        return []
    rows = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "\t" not in line:
            continue
        name, text = line.split("\t", 1)
        rows.append((split_dir / "images" / name.strip(), text.strip()))
    return rows


def check_dataset(data_root: Path) -> dict:
    report = {}
    for split in ("train", "val"):
        rows = read_labels(data_root / split)
        missing = [str(p) for p, _ in rows if not p.exists()]
        report[split] = {"labelled": len(rows), "missing_images": len(missing)}
    return report


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate via Levenshtein distance (pure Python)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    prev = list(range(len(hypothesis) + 1))
    for i, rc in enumerate(reference, 1):
        cur = [i]
        for j, hc in enumerate(hypothesis, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(reference)


def train(data_root: Path, epochs: int, batch_size: int, lr: float,
          out_path: Path) -> None:
    if not TORCH_AVAILABLE:
        print("PyTorch is not installed. Install with: pip install torch")
        print("Dataset check:", check_dataset(data_root))
        sys.exit(2)

    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    from src.model import build_model, greedy_ctc_decode

    class LineDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            path, text = self.rows[i]
            gray = load_grayscale(path)
            box = Box(0, 0, gray.shape[1], gray.shape[0])
            img = normalize_crop(gray, box, target_height=64)
            return torch.from_numpy(img).unsqueeze(0), encode_text(text), text

    def collate(batch):
        images, targets, texts = zip(*batch)
        max_w = max(img.shape[2] for img in images)
        padded = torch.ones(len(images), 1, 64, max_w)  # white padding
        for i, img in enumerate(images):
            padded[i, :, :, :img.shape[2]] = img
        flat_targets = torch.tensor(
            [t for seq in targets for t in seq], dtype=torch.long)
        target_lengths = torch.tensor([len(s) for s in targets], dtype=torch.long)
        return padded, flat_targets, target_lengths, texts

    train_rows = read_labels(data_root / "train")
    val_rows = read_labels(data_root / "val")
    if not train_rows:
        print(f"No training data found under {data_root}/train "
              "(need images/ + labels.tsv). See data/README.md.")
        sys.exit(2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | train={len(train_rows)} val={len(val_rows)}")
    model = build_model().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = DataLoader(LineDataset(train_rows), batch_size=batch_size,
                        shuffle=True, collate_fn=collate)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, batches = 0.0, 0
        for images, targets, target_lengths, _ in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)  # (T, B, C)
            input_lengths = torch.full(
                (images.size(0),), logits.size(0), dtype=torch.long)
            loss = ctc(logits.log_softmax(2), targets,
                       input_lengths, target_lengths)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total_loss += float(loss.item())
            batches += 1
        print(f"epoch {epoch}/{epochs}  CTC loss {total_loss / max(batches,1):.4f}")

        if val_rows:  # honest validation: CER on held-out writers if split so
            model.eval()
            errors = []
            with torch.no_grad():
                for path, text in val_rows[:200]:
                    gray = load_grayscale(path)
                    img = normalize_crop(
                        gray, Box(0, 0, gray.shape[1], gray.shape[0]))
                    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
                    pred = model(tensor).argmax(2).squeeze(1).tolist()
                    errors.append(cer(text, greedy_ctc_decode(pred)))
            print(f"  validation CER (first {len(errors)}): "
                  f"{sum(errors)/len(errors):.3f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "charset": URDU_CHARSET},
               out_path)
    print(f"Saved checkpoint to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="output/crnn_urdu.pt")
    parser.add_argument("--check", action="store_true",
                        help="only verify dataset layout / dependencies")
    args = parser.parse_args()

    if args.check:
        print("PyTorch available:", TORCH_AVAILABLE)
        print("Dataset check:", check_dataset(Path(args.data)))
        print("Charset size (incl. CTC blank):", len(URDU_CHARSET) + 1)
        return
    train(Path(args.data), args.epochs, args.batch_size, args.lr, Path(args.out))


if __name__ == "__main__":
    main()
