# Urdu Handwriting OCR

A BS Artificial Intelligence final-year project: recognise handwritten
Urdu text from scanned/photographed pages. The system segments a page
into lines and word-like boxes with classical image processing, then
recognises each line with a CRNN (CNN + BiLSTM + CTC) sequence model.

> **Status, honestly:** the preprocessing pipeline and demo run
> end-to-end offline today. The CRNN architecture and training script
> are implemented but **no trained weights are included and no
> recognition accuracy is claimed** — that requires a real labelled
> Urdu handwriting dataset and PyTorch (see `data/README.md`).

## Problem

Urdu is written in a cursive Nastaliq script, right to left, with
letters that join (or deliberately do not join) inside words and dots/
diacritics above and below the baseline. Most OCR tooling targets
Latin scripts, so handwritten Urdu documents — exam papers, forms,
historical records — still have to be transcribed manually. This
project builds the full pipeline for line-level Urdu handwriting
recognition and evaluates each stage honestly.

## Architecture

```
Page image
  -> grayscale + 3x3 median denoise
  -> Otsu binarization
  -> line segmentation      (horizontal projection profile)
  -> word segmentation      (vertical projection, right-to-left order)
  -> height normalisation   (64 px, aspect ratio preserved)
  -> CRNN recogniser        (CNN -> BiLSTM -> CTC, PyTorch)
  -> greedy CTC decoding    (beam search + language model = future work)
```

| Module | Responsibility |
|---|---|
| `src/preprocess.py` | Grayscale/PGM IO, Otsu, denoise, line/word segmentation, crop normalisation (NumPy + Pillow only) |
| `src/sample_data.py` | Generates a labelled **sample** page (printed-style rendering, not handwriting) for the offline demo |
| `src/model.py` | CRNN definition, Urdu charset (57 symbols + CTC blank), pure-Python CTC encode/decode; PyTorch import is guarded |
| `src/train.py` | CTC training + validation CER; `--check` validates dataset/dependencies without training |
| `demo.py` | End-to-end preprocessing demo; uses a trained checkpoint automatically if one exists |

## How to run

```bash
pip install -r requirements.txt        # numpy + Pillow
python demo.py                         # sample page -> lines/words/crops
python demo.py --image my_page.png     # your own scanned page
python test_preprocess.py              # smoke tests
python -m src.train --check            # dataset / dependency check
```

Demo output (`output/`): `sample_page.png`, `binarized.png`,
`line_*.png` and `line_*_word_*.png` crops, and `summary.json` with
boxes and CRNN input shapes.

### Training (optional dependency)

```bash
pip install torch                      # CPU build works; GPU recommended
# place data under data/train and data/val (see data/README.md)
python -m src.train --data data --epochs 50 --batch-size 32
python demo.py                         # now also prints CRNN decoding
```

## Tech stack

Python 3.10+, NumPy, Pillow (preprocessing/demo); PyTorch (optional,
CRNN training/inference). No network access is needed at run time.

## Dataset

No dataset is bundled. `data/README.md` lists public options to
investigate (UPTI for printed Urdu, the CENPARMI Urdu database,
community Kaggle uploads, KHATT Arabic for transfer learning) with
licence checks, plus a protocol for collecting your own
writer-independent dataset. The demo's sample page is a printed-style
font rendering with light noise, generated locally and labelled as a
sample — it exercises segmentation only.

## Evaluation plan

1. **Segmentation:** line-detection precision/recall against manually
   marked line boxes on held-out pages; word-box over/under-
   segmentation rate. On the built-in 3-line sample, line segmentation
   found 3/3 lines; word segmentation returned 9/8/3 boxes against
   7/7/4 true words — the expected heuristic error for Nastaliq, and a
   baseline to improve, not a success claim.
2. **Recognition:** Character Error Rate (CER) and Word Error Rate
   (WER) on a **writer-independent** test set (no writer shared with
   training), reported with the dataset size and writer count.
   `src/train.py` already computes validation CER during training.
3. **Ablations:** with/without denoise; Otsu vs adaptive threshold;
   printed-data pre-training vs training from scratch.
4. **Error analysis:** confusion between similar letter shapes,
   missing/extra dots, joined-word splits — categorised on a fixed
   sample of failures.

## Limitations

- Projection-profile segmentation assumes roughly horizontal,
  separated lines; slanted Nastaliq lines and overlapping words will
  produce imperfect boxes.
- Word boxes are heuristic (internal non-joining letters create gaps);
  line-level recognition is therefore the primary path.
- Without training data the recogniser produces nothing — the demo
  says so instead of printing a fabricated transcription.

## Future scope

- Train on a collected/public Urdu handwriting corpus; report CER/WER.
- Replace projection segmentation with a learned layout model
  (e.g. a small U-Net / DBNet-style text detector).
- Transformer or attention-based recogniser (TrOCR-style) fine-tuned
  for Urdu; beam-search decoding with an Urdu language model.
- Skew correction, adaptive thresholding for uneven lighting.
- A simple web/mobile front end: photograph a page, get editable text.
