# Model A - CRNN + CTC (printed Urdu, UTRSet-Real)

Read [../CLAUDE.md](../CLAUDE.md) first. **Rule 0 applies: update this file whenever
you change CRNN code, config, or results.**

**Status: DONE. Test CER 0.1002, WER 0.3908 (2026-11-28). Do not retrain or
re-evaluate on test; the number is final.**

> **The handwritten domain (NUST-UHWR) was removed from the project on
> 2026-12-08** at the user's direction. Its finished baseline (test CER 0.1068,
> WER 0.3829) stays in `reports/experiment_log.md` and in git history
> (commit `feb170e` and earlier), and its checkpoint still works in the
> out-of-repo demo app - but it is **not part of this study any more** and must
> not appear in any results table. Some evidence quoted below (width margins,
> the mirroring A/B, the plateau history) was measured on that dataset while it
> was in scope; it is kept because it justifies design choices that still stand.

---

## What it is

A CRNN built from scratch in this repository. **Nothing is downloaded** - the model
is randomly initialised and learns only from the project's data. 8,785,176
parameters with the printed vocabulary (152 CTC outputs).

Three stages:

1. **CNN** - turns pixels into features and collapses image *height* to 1 while
   keeping *width* as a sequence. A 64-pixel-tall line becomes a row of feature
   vectors, one per horizontal position.
2. **BiLSTM** - reads that row in both directions. Bidirectional matters for Urdu:
   letters join, so a letter's shape depends on neighbours on both sides.
3. **CTC head** - one score per character per frame, plus the blank. CTC handles
   alignment, so no character-level bounding boxes are needed.

The feature sequence runs left to right, which is *visual* order. Urdu renders
right to left, so the leftmost frame corresponds to the *end* of the logical
string. This is handled by mirroring the image (`flip_horizontal: true`) and
keeping transcriptions in logical order. **Never reverse the stored string.**
The mirroring fix was proven in a controlled A/B (CER 0.70 -> 0.27 at equal
budget, on the handwritten data then in scope); it applies to printed Urdu for
exactly the same reason, and `scripts/ab_test_flip.py` can re-run the A/B on
UTRSet-Real.

---

## Width arithmetic - verified, do not change casually

Height collapses to 1. Width is downsampled by exactly 4: two 2x2 max-pools halve
it, and every later pool uses stride (2, 1), touching height only.

```
T = floor(floor(W / 2) / 2)      # src/crnn/model.py: output_width()
```

CTC needs `T >= label length + one frame per pair of identical adjacent
characters`. W/4 was chosen after measuring the margins over a full line-level
corpus (then NUST-UHWR: 0 violations at W/4, 59 at W/8). For UTRSet-Real the
same check is enforced two ways:

- `src/data/prepare_dataset.py` excludes the **10 training records** that cannot
  produce enough frames at height 64 (documented in `EXCLUSIONS` and in
  `reports/dataset_card.md`; none is in test).
- `LineImageDataset` re-checks every row at load time and raises with a clear
  message.

**If you change the CNN's pooling, re-run this check against the manifests
before training.**

Input height must be **32 or 64** - the final height-collapsing convolution has a
fixed kernel. This project uses 64; scans are resized to it by the loader.

---

## Files

| File | Purpose |
| --- | --- |
| `src/crnn/model.py` | architecture, `output_width()`, `n_parameters()` |
| `src/crnn/dataset.py` | manifest-backed dataset, resize, padding, CTC lengths |
| `src/crnn/decode.py` | greedy CTC decoding only |
| `src/crnn/train.py` | training loop, validation, checkpointing, CSV log |
| `src/crnn/evaluate.py` | held-out split evaluation, latency, per-sample CER |
| `scripts/overfit_test.py` | pipeline sanity check |
| `scripts/predict_image.py` | single-image demo, **not** part of evaluation |
| `configs/crnn_printed.yaml` | all result-affecting settings |
| `notebooks/02_colab_crnn_printed.ipynb` | the full GPU run (writes to Drive directly) |

---

## Gotchas that cost time before - do not undo these

- **Inputs are standardised with pixel statistics measured on THIS dataset's
  TRAINING split** (UTRSet-Real: mean 0.570364, std 0.195030, set explicitly in
  `configs/crnn_printed.yaml`). These scans are grey book paper, not white;
  statistics from another corpus shift every input by about two standard
  deviations and produce nonsense silently. `dataset_kwargs()` in `train.py` is
  the one definition of the loader settings; `evaluate.py`, `predict_image.py`
  and the out-of-repo demo all import it.
- **Padding is expressed in the standardised space** and uses the dataset's own
  background (modal pixel 0.714 for these grey scans, `background_value` in the
  config). Padding with white or with zero pastes blocks of the wrong brightness
  onto the page.
- **`input_lengths` come from each sample's TRUE width** (after resize:
  `effective_width()`), never the padded batch width. Otherwise CTC is told to
  account for padding as if it were image.
- **CTC loss runs in float32 even under AMP.** It sums many log probabilities and
  is numerically unstable in half precision. `train.py` does `log_probs.float()`.
- **`evaluate.py` takes the vocabulary from the checkpoint**, not from the
  manifests. Output indices are fixed at training time; a vocabulary that drifted
  since would decode to the wrong characters silently.
- **`print(..., flush=True)` on the epoch line.** Python block-buffers stdout when
  it is not a terminal, so without this nothing appears in a notebook cell or a log
  file until the run ends. Use `python -u` when launching too.
- **`RemoveEmptyStrings` must stay out of the jiwer word transform** in
  `src/evaluation/metrics.py`. It drops empty *sentences* from the list, which
  breaks reference/hypothesis alignment the moment an untrained model predicts "".
  This was a real bug caught by the overfit test; four regression tests guard it.
- **`float(loss.detach())`**, not `float(loss)`, in the training loop.
- **Batches are width-bucketed** (`WidthBucketSampler`). With random batching a
  third or more of every batch tensor was blank padding (65.9% -> 12.8% measured
  on the printed smoke run), which normalisation layers fold into their
  statistics. This is a correctness fix, not a speed option.

---

## Commands

```bat
REM 1. Pipeline sanity check, a few minutes on CPU. Expect PASSED, CER 0.0000.
python scripts/overfit_test.py --samples 8 --steps 300

REM 2. Local smoke run of the training loop, CPU.
REM    val_CER 1.0000 here is CORRECT, not a failure - see "CTC learning stages".
python -m src.crnn.train --config configs/crnn_printed.yaml ^
  --limit-train 300 --limit-val 100 --epochs 2 --batch-size 8 --run-name smoke_local

REM 3. Full run - Colab GPU, via notebooks/02_colab_crnn_printed.ipynb. ALREADY DONE.

REM 4. Final evaluation. ALREADY DONE (2026-11-28) - do not run on test again.
python -m src.crnn.evaluate ^
  --checkpoint outputs/checkpoints/crnn_printed_best.pt --split test

REM 5. Demo on one image (one TEXT LINE per image, not a page).
python scripts/predict_image.py ^
  --checkpoint outputs/checkpoints/crnn_printed_best.pt --image my_line.jpg
```

`train.py` never opens the test manifest. Best checkpoint is selected on
validation CER alone.

---

## CTC learning stages - read before calling a run "broken"

CTC passes through predictable stages. A high CER early is not a bug:

1. **All blanks.** Loss falls while every prediction is empty and CER sits at 1.0.
   The printed run spent its first two epochs here (val CER 1.0000).
2. **Dominant character.** The model emits the most frequent character and a rough
   word rhythm. CER around 0.8, WER slightly above 1.0 because it inserts more
   word-like tokens than it gets right.
3. **Real characters**, then words. The printed run broke out at epoch 3
   (val CER 0.53) and reached 0.0915 by epoch 23.

**Diagnosis rule:** if loss falls but CER stays at 1.0 and predictions are empty,
the model is in stage 1 - train longer. If loss falls and predictions are
non-empty but CER stays high, suspect label encoding or decoding. If loss does not
fall at all, suspect the gradient path, learning rate, or CTC lengths.

---

## Architecture history - so it is not rediscovered

Two findings from the first training attempts (on the handwritten corpus then in
scope) shaped the architecture that the printed model uses unchanged:

1. **The first full run stalled** (training loss flat at ~2.85 for 30 epochs,
   CER 0.73). The fixes that ended up in the code: width-bucketed batching (a
   correctness fix for normalisation statistics), measured per-dataset input
   standardisation, GroupNorm instead of BatchNorm, and lr 1e-3.
2. **Mirroring the image is load-bearing.** Urdu is right-to-left; CTC aligns
   monotonically. The controlled A/B at equal budget: CER 0.70 unflipped vs 0.27
   flipped. `flip_horizontal: true` is a property of the trained checkpoint -
   feeding an unflipped image to a flipped-trained model produces fluent-looking
   nonsense.

Checkpoints trained before these fixes do not load or are invalid. Every
`smoke_local_*`, `local_demo_*`, `bucket_check_*` and `diag*` checkpoint in
`outputs/checkpoints/` is a diagnostic and must never appear in a results table.

---

## RESULT - printed baseline, 2026-11-28 (FINAL)

| | |
| --- | --- |
| **test CER** | **0.1002** (raw 0.1002) |
| **test WER** | **0.3908** (raw 0.3908) |
| characters | S=3,671 D=3,868 I=2,360 H=91,296, ref_len=98,835 |
| words | S=6,223 D=1,031 I=1,066 H=14,034, ref_len=21,288 |
| exact matches | 215 / 2,096 |
| checkpoint | `crnn_printed_best.pt`, epoch 23, val CER 0.0915 |
| training | Colab T4, 30 epochs, 29.8 min, batch 16, lr 1e-3, AMP |
| latency | 12.7 ms/image, batch 1, Tesla T4 |
| peak GPU memory | 2,827 MB |
| parameters | 8,785,176 |
| decoding | greedy, no language model |

Normalized and raw scores agree to four decimals, so the normalization choices
are not carrying the result. The checkpoint lives on the user's Google Drive at
`MyDrive/urdu_ocr/outputs/checkpoints/`, not in this repository.

Validation CER fell steeply to epoch 9, improved slowly to epoch 23, then drifted
and worsened by epoch 30 while training loss kept falling - ordinary overfitting.
The full per-epoch table is in `reports/experiment_log.md` (2026-11-30).

Deletions slightly exceed substitutions, so the model drops a character more
often than it misreads one. The five worst samples are all one- or two-word
fragments, where CER's denominator is tiny; that is the metric on short
references, not a separate failure mode.

These numbers are the CRNN side of the comparison. The VLM side
([VLM.md](VLM.md)) must be scored on the same manifests with the same
`src/evaluation/` code, and its latency and memory measured on the same device
class (T4).
