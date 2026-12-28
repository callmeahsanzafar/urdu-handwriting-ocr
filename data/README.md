# Dataset guidance — Urdu handwriting OCR

No dataset is bundled with this project, and the sample page produced
by `demo.py` is a printed-style rendering, **not** handwriting data.
Training the CRNN needs a real, labelled Urdu handwriting corpus.
Always check the licence/terms of any dataset before use, and cite it
in your report.

## Public datasets to look for

Search for these by name (availability and download terms change):

1. **UPTI — Urdu Printed Text Image dataset** (printed Nastaliq lines;
   useful for pre-training / printed-OCR baselines, not handwriting).
2. **CENPARMI Urdu database** (Concordia University; handwritten Urdu
   words/characters collected for recognition research — access is
   usually by request to the lab).
3. **Urdu handwritten character/word datasets on Kaggle** (several
   community uploads; quality and labelling vary — inspect samples,
   check for duplicate writers leaking across splits, and verify the
   stated licence before relying on one).
4. **KHATT** (Arabic handwriting, KFUPM) and other Arabic-script
   corpora — not Urdu, but usable for transfer-learning experiments
   because the script overlaps; report this honestly as Arabic data.
5. **IAM Handwriting Database** (English) — only for pipeline sanity
   checks of the CRNN code, not for Urdu results.

## Collecting your own data (recommended for an FYP)

- Recruit 20–50 writers; each writes the same 30–60 Urdu sentences
  plus free text, on plain paper, scanned/photographed at ≥300 dpi.
- Get written consent; store writer IDs so splits can be
  **writer-independent** (no writer in both train and test — otherwise
  accuracy figures are inflated and not credible).
- Label at line level in a TSV (`filename<TAB>text`), double-check
  labels with a second reader, and keep a held-out test set untouched
  until final evaluation.

## Expected layout for `src/train.py`

```
data/
  train/
    images/0001.png ...
    labels.tsv        # filename<TAB>urdu line text
  val/
    images/...
    labels.tsv
```

Line images should be single text lines (the output of the
segmentation step in `src/preprocess.py`), grayscale, dark ink on
light background. They are height-normalised to 64 px in training.

## Size guidance (rule of thumb, not a guarantee)

- A few thousand labelled lines: pipeline proof-of-concept, high CER.
- Tens of thousands of lines from many writers: a usable student
  model; expect errors on similar letter shapes and diacritic dots.
- Printed-text data (e.g. UPTI-style) can pre-train the CNN, then
  fine-tune on handwriting — a sound methodology point for the viva.
