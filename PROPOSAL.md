# Final Year Project Proposal

**Title:** Urdu Handwriting OCR — Line Segmentation and CRNN-Based
Recognition of Handwritten Urdu Text

**Programme:** BS Artificial Intelligence (8th semester)
**Student:** ______________________  **Supervisor:** ______________________

## Abstract

Urdu, Pakistan's national language, is written in the cursive Nastaliq
script, which makes optical character recognition substantially harder
than for Latin scripts: letters join within words, some letters do not
join, text runs right to left, and distinguishing dots sit above and
below the baseline. As a result, handwritten Urdu documents are still
transcribed manually. This project designs and implements an end-to-end
Urdu handwriting OCR pipeline: image preprocessing (denoising and Otsu
binarization), line and word segmentation using projection profiles,
and line-level recognition with a Convolutional Recurrent Neural
Network (CRNN) trained with Connectionist Temporal Classification
(CTC). The preprocessing and segmentation stages are implemented and
demonstrated offline; the recognition model is implemented and will be
trained and evaluated on a labelled Urdu handwriting dataset with a
writer-independent test split, reporting Character and Word Error
Rates. The project aims to provide a working, honestly evaluated
baseline for Urdu handwriting recognition that can be extended with
learned layout analysis and language-model decoding.

**Keywords:** OCR, Urdu, Nastaliq, CRNN, CTC, handwriting recognition,
document image analysis

## Objectives

1. Implement a robust preprocessing stage (grayscale conversion,
   denoising, binarization) for scanned/photographed Urdu pages.
2. Segment pages into text lines and word-like regions, handling
   right-to-left reading order.
3. Implement a CRNN (CNN + BiLSTM + CTC) recogniser for Urdu lines.
4. Prepare/obtain a labelled Urdu handwriting dataset with a
   writer-independent train/validation/test split.
5. Evaluate segmentation quality and recognition CER/WER, with error
   analysis of typical Nastaliq failure cases.

## Scope

**In scope:** single-page, roughly horizontal handwritten Urdu;
line-level recognition; offline processing on a standard PC (GPU only
to speed up training); evaluation on held-out writers.

**Out of scope:** printed-text OCR as the primary target, form/table
layout understanding, real-time video OCR, and languages other than
Urdu (Arabic-script transfer learning may be explored only as a
training aid and will be reported as such).

## Methodology

1. **Literature and dataset survey** — Urdu/Arabic OCR approaches;
   public corpora (e.g. UPTI printed text, CENPARMI Urdu, KHATT
   Arabic) and their licences; decide collect-vs-reuse.
2. **Preprocessing** — median denoise, Otsu thresholding; compare with
   adaptive thresholding on unevenly lit samples.
3. **Segmentation** — horizontal projection for lines, vertical
   projection for word-like boxes (right-to-left ordering);
   height-normalise crops to 64 px for the recogniser.
4. **Recognition model** — CRNN: CNN feature extractor, two-layer
   bidirectional LSTM, CTC output over a 57-symbol Urdu charset plus
   blank; greedy decoding first, beam search if time permits.
5. **Training** — CTC loss, Adam optimiser; optional pre-training on
   printed Urdu lines, then fine-tuning on handwriting; data
   augmentation (small rotations, thickness/noise variation).
6. **Evaluation** — line-segmentation precision/recall; CER/WER on a
   writer-independent test set; ablations and categorised error
   analysis. No accuracy figure will be reported without its dataset,
   split and writer count.

## Timeline (16 weeks)

| Weeks | Milestone |
|---|---|
| 1–2 | Literature survey, dataset decision, environment setup |
| 3–4 | Preprocessing + line/word segmentation, demo on sample pages |
| 5–6 | Dataset collection/preparation and labelling, splits frozen |
| 7–10 | CRNN implementation and training, validation CER tracking |
| 11–12 | Hyperparameter/augmentation experiments, ablations |
| 13–14 | Final evaluation on test set, error analysis |
| 15–16 | Report writing, presentation and viva preparation |

## Expected outcomes

- A runnable pipeline that takes a page image and produces line/word
  crops and recognised Urdu text.
- Measured segmentation quality and recognition CER/WER on held-out
  writers, with limitations stated plainly.
- A documented codebase (README, dataset guidance, training script)
  that future students can extend — e.g. with a learned text detector,
  a transformer recogniser, or language-model decoding.
- A final report and presentation demonstrating the system on unseen
  handwritten samples.

## Resources required

Standard PC for development and inference; GPU access (lab or cloud
free tier) recommended for training; scanner or phone camera for data
collection; volunteer writers with consent forms if collecting data.
