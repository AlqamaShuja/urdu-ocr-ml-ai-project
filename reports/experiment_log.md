# Experiment log

Append-only. One entry per setup change, dataset action or training run.
Never edit a past entry; add a correcting entry instead.

---

## 2026-11-02 - Step 1: local environment setup

**Machine:** local Windows PC (Windows 11 Pro 10.0.26200), Intel Core i5-7440HQ
(4 cores), 24 GB RAM, NVIDIA Quadro M620 2 GB (driver 553.46), 305 GB free on E:.

**Verified present:**

| Tool | Version |
| --- | --- |
| Python (default `python`) | 3.12.10 |
| pip | 26.2.2 (upgraded from 25.0.1) |
| Git | 2.55.0.windows.2 |

**Notes on the base system:**

- Python 3.15 is also installed and is the `py` launcher default (`py -0p` shows
  `-V:3.15 *`). The project venv was built from Python 3.12 explicitly. Use
  `python` from the activated venv, not `py`, to avoid landing on 3.15.
- Jupyter was **not** installed system-wide, contrary to the initial project
  assumption. It is now installed inside the project venv instead, which is the
  better outcome for reproducibility.

**Virtual environment:** `.venv`, Python 3.12.10.

**Installed (local, CPU only):** numpy 2.5.4, pandas 3.1.0, pillow 13.0.0,
opencv-python 5.0.0.93, matplotlib 3.11.2, tqdm 4.70.1, pyyaml 6.0.3,
jiwer 4.0.0, jupyter 1.1.1, ipykernel 7.4.0, torch 2.15.0+cpu.

All are Python 3.12 compatible; no version conflict required a 3.11 fallback.

**Jupyter kernel registered:** `urdu-ocr`, display name "Python (Urdu OCR)".

**Verification result (`scripts/check_env.py`):** 3 of 4 groups pass.

- Python interpreter: PASS
- Core packages: PASS
- Urdu Unicode round-trip: PASS (17 code points, logical order preserved)
- PyTorch: **FAIL** - `OSError [WinError 126]` loading `torch/lib/shm.dll`

**Open issue:** the Microsoft Visual C++ 2015-2022 x64 Redistributable is not
installed. Confirmed by `C:\Windows\System32\vcruntime140_1.dll` being absent and
the registry key `HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\X64` not
existing. All nine torch DLLs are present, so the wheel itself is intact. Fix
pending: install the redistributable (admin required), then re-run
`scripts/check_env.py`.

**Not done yet:** no dataset verified or downloaded, no Colab session started, no
model code written, no training run.

---

## 2026-11-02 - Step 1b: dependency versions pinned

**Reason:** the first install was unpinned and resolved to the newest release of
every package, giving pandas 3.1.0, opencv-python 5.0.0.93, pillow 13.0.0,
matplotlib 3.11.2, numpy 2.5.4, jiwer 4.0.0 and ipykernel 7.4.0. Those are major
version jumps whose APIs differ from published OCR tutorials and documentation.
For a beginner-run project on a deadline that is debugging cost with no research
benefit, so each package was pinned to its mature line.

**Downgraded:**

| Package | Was | Now |
| --- | --- | --- |
| numpy | 2.5.4 | 2.2.6 |
| pandas | 3.1.0 | 2.3.3 |
| opencv-python | 5.0.0.93 | 4.14.0.94 |
| pillow | 13.0.0 | 11.3.0 |
| matplotlib | 3.11.2 | 3.10.9 |
| jiwer | 4.0.0 | 3.1.0 |
| ipykernel | 7.4.0 | 6.31.0 |

**Unchanged:** tqdm 4.70.1, pyyaml 6.0.3, jupyter 1.1.1, torch 2.15.0+cpu
(now pinned explicitly in the README install command).

**Verified:** `pip check` reports "No broken requirements found." All eight core
packages import at the pinned versions. The `urdu-ocr` Jupyter kernel was
re-registered after the ipykernel downgrade.

**Still blocked:** PyTorch cannot load until the Microsoft Visual C++ 2015-2022
x64 Redistributable is installed. Unrelated to the pinning; see the previous entry.

---

## 2026-11-02 - Step 1c: environment verified, Step 1 complete

**Fix applied:** the Microsoft Visual C++ 2015-2022 x64 Redistributable was
installed. `C:/Windows/System32/vcruntime140_1.dll` is now present (50,112 bytes).

**`scripts/check_env.py` result: PASSED (exit code 0), all four groups.**

| Check | Result |
| --- | --- |
| Python interpreter | 3.12.10, inside `.venv` |
| Core packages | all 8 import at pinned versions |
| torch | 2.15.0+cpu loads |
| CPU tensor op | correct (18.0) |
| CTC loss forward+backward | works, loss 4.5164, gradient populated |
| CUDA available | False - expected and correct for a CPU build |
| Urdu Unicode round-trip | preserved, 17 code points, logical order |

The CTC check matters beyond setup: CTC loss is the training objective of the
CRNN baseline, so this confirms the core of Model A is available and
differentiable on CPU before any model code is written.

**`requirements-lock.txt` generated:** 126 pinned packages including
`torch==2.15.0+cpu`. Note the `+cpu` local version tag - reinstalling from plain
PyPI would silently fetch a different build, so the CPU index URL must be used.

**Step 1 is complete.** Local environment is reproducible and verified.

**Still not done:** no dataset verified, downloaded or inspected; no Colab session
run; no model code; no training. Next action is Step 2, dataset verification from
the official pages only.

---

## 2026-11-02 - Step 2a: dataset candidates verified from official pages

Nothing downloaded. Official pages read and recorded in reports/dataset_card.md.

**Corrections to the project brief:**

1. The brief's NUST-UHWR URL (zenodo.org/records/10548922) returns HTTP 404 on
   both the page and the REST API. The dataset is at Zenodo record 21674269,
   DOI 10.5281/zenodo.21674269, by Ul-Hasan and Shafait. Verified: CC BY 4.0,
   open access, UHWR.zip 158,934,492 bytes, MD5 e367ff83c147671f4ae569bc63480af9.
2. The brief described NUST-UHWR as having 10,606 lines with splits. The record
   states 10,606 images but its manifests label only 10,605: image 03598.jpg is
   unreferenced and has no transcription. Stated splits 8,484/1,061/1,061;
   manifest splits 8,483/1,061/1,061. The record documents this itself.
3. IIIT Synthetic-R-Urdu is confirmed word-level (838,500 stated total, but the
   three split counts sum to 838,530) and states NO licence at all. The brief
   assumed a licence would be verifiable; it is not. Must be resolved with the
   maintainers before training on it.
4. IIIT-Urdu is confirmed line-level, 1,610 images, CC BY 4.0, and the page states
   it "can be used only for testing purposes". Its Train and Test download links
   point to the same test.zip. There is no training data, as the brief suspected.

**Blocking design question identified:** no line-level printed Urdu TRAINING set
exists among the candidates, while the handwritten set is line-level. Options A/B/C
are written up in reports/dataset_card.md. Awaiting the researcher's decision
before any download.

---

## 2026-11-02 - Step 2b: printed-domain design decided (Option A)

**Decision by the researcher: Option A. The printed task stays word-level.**

Printed = Synthetic-R-Urdu (word-level, official splits, subsampled).
Handwritten = NUST-UHWR (line-level, official splits retained).
Two separate tasks; CRNN-versus-VLM is compared within each domain only.

**Consequences recorded in reports/dataset_card.md:**

- Printed and handwritten CER/WER are never compared, averaged or plotted on a
  shared axis without stating the granularity.
- Printed WER degenerates to single-word WER and must be labelled as such. CER is
  the primary printed metric.
- The domains differ in image height (32 px printed, 64 px handwritten), so each
  gets its own CRNN input configuration, documented rather than forced to match.
- IIIT-Urdu is dropped from the headline comparison: it is line-level printed data
  and cannot test word-level printed models. Qualitative side observation only.
- The Synthetic-R-Urdu licence gap is now on the critical path.

**Decision by the researcher: no downloads yet.** Nothing fetched. Planned order
when instructed: NUST-UHWR first (licence clear), Synthetic-R-Urdu only after the
licence reply arrives.

**Created:** reports/licence_enquiry_iiit.md - a ready-to-send enquiry to
ocr.nltm@research.iiit.ac.in, the only contact address published at
https://ilocr.iiit.ac.in/contact/. Not sent yet.

---

## 2026-11-02 - Step 2c: NUST-UHWR downloaded, verified and audited

**Downloaded:** UHWR.zip from Zenodo record 21674269.
Size 158,934,492 bytes, matching the record exactly.
**MD5 verified: e367ff83c147671f4ae569bc63480af9 - MATCH.**
Extracted to data/raw/nust_uhwr/UHWR/ (330 MB on disk). Not committed to git.

Synthetic-R-Urdu was deliberately NOT downloaded: its licence is still unknown
and the enquiry has not been answered.

**Audit tool created:** scripts/audit_nust_uhwr.py. Run with `python -I` and the
data path as an argument, since the dataset is downloaded data.
Report: reports/dataset_audit_nust_uhwr.md.

**Every figure stated by the Zenodo record checked out:** 10,606 images on disk,
8,483/1,061/1,061 manifest records (10,605 labelled), 0 missing, 0 corrupt, all
images exactly 64 px high, widths 200-2,170, 0 empty labels, 116 distinct
characters exactly matching chars.txt, 0 image IDs shared between splits.

Image-to-label alignment was spot-checked visually: 07955.jpg renders exactly its
transcription, so there is no systematic off-by-one shift.

**New finding, NOT documented by the Zenodo record: a label conflict.**
04745.jpg and 04746.jpg are byte-identical (both MD5
b0b7bf6baf997080550f0dff00e2891e) but carry different transcriptions and sit in
different splits (train and val respectively). Identical pixels cannot depict two
sentences, so one label is wrong. Resolved by opening the image: it shows the
TRAIN label. The validation record therefore points at the wrong picture.

**Decision: exclude 04745.jpg from validation, keep 04746.jpg in train.** This
closes the train/validation leak and removes a record that would have punished a
correct reading. The audit script was extended to detect label conflicts in
duplicate groups, not just duplication.

**Usable counts for this project: 8,483 train / 1,060 val / 1,061 test = 10,604.**
The test split is untouched; the leak was train-to-validation only, so headline
test metrics are unaffected.

**Reported, not removed:** identical transcriptions appear in train and val (83),
train and test (84), val and test (8). Different writers, same sentence - valid in
a handwriting corpus, but it lets a model score partly from memorised text.
Goes in threats to validity.

**Normalization evidence gathered (decision still open):** NFC changes 318 labels,
NFKC 452, NFD 4,967. NFD is ruled out. NFKC expands the Arabic Presentation Forms
U+FDF2, U+FDFA and U+FE85 (154 occurrences) into constituent letters, which is a
FAIRNESS issue: a generative VLM will emit spelled-out letters, not the ligature
code point, and without NFKC would be scored wrong for a correct reading. Also
present are Arabic letter variants that normalization does not fold
(U+064A, U+0647, U+0629, U+0623, U+0624) and 12 stray Latin letters.
NFKC plus whitespace collapsing is recommended in reports/dataset_card.md,
awaiting confirmation.

**Audit verdict: 2 problems found, both now resolved by documented exclusions.**
Not yet done: manifests not built, no vocabulary, no model code, no training.

---

## 2026-11-02 - Step 2d: normalization decided, shared evaluation code, manifests

**Decision by the researcher: NFKC plus folding Arabic letter variants to Urdu forms.**

**One correction to my earlier framing.** I had listed U+0624 (ؤ) as an Arabic
variant to fold. It is not: it is standard Urdu, used in words such as jao and
banao, and its 171 occurrences confirm genuine usage rather than annotation noise.
It is NOT folded. The same applies to U+0622 آ (1,870), U+0626 ئ (5,028),
U+06BE ھ (6,638) and U+06D2 ے (22,196), all genuine Urdu letters.

**Evidence that justified folding the rest** - measured over 554,720 characters.
In each case the Arabic form is a rounding error beside the Urdu form, which is
the signature of annotator keyboard inconsistency, not a distinction the writers
made on paper:

| Arabic form | Count | Urdu form | Count | Arabic share |
| --- | --- | --- | --- | --- |
| U+064A ي | 26 | U+06CC ی | 43,659 | 0.06% |
| U+0647 ه | 14 | U+06C1 ہ | 23,699 | 0.06% |
| U+0629 ة | 22 | U+06C1 ہ | 23,699 | 0.09% |
| U+0623 أ | 2 | U+0627 ا | 53,874 | 0.004% |
| U+0643 ك | 0 | U+06A9 ک | 29,743 | absent |

U+0643 never occurs in the ground truth but is mapped anyway, because the
normalizer also runs over model predictions and a VLM trained largely on Arabic
may emit the Arabic form.

**Digits are NOT folded.** Both ASCII 0-9 (2,388) and extended Arabic-Indic
U+06F0-U+06F9 (124) occur, so annotation is inconsistent - but unlike the letter
pairs, these glyphs look clearly different on the page. A model reading "4" where
the image shows "۴" has genuinely misread it, and folding would hide that error.

**Diacritics are KEPT** in the primary metric. They are 878 of 554,720 characters
(0.16%). A diacritic-insensitive secondary score is available via
strip_diacritics().

**Created:**

- src/evaluation/normalize_text.py - the single place normalization happens.
- src/evaluation/metrics.py - corpus-aggregated CER/WER with S/D/I counts,
  reporting both normalized (primary) and raw (stricter secondary) numbers.
  Spaces count as characters. 1-CER is never reported as "accuracy", since CER
  can exceed 1.0.
- scripts/test_evaluation.py - **59 assertions, all passing.** Includes the
  fairness case: a model that spells out the U+FDFA ligature scores CER 0.0
  against the single ligature code point.
- src/data/prepare_dataset.py - manifest builder, exclusions declared in code
  rather than applied silently.
- src/data/vocabulary.py - CTC vocabulary, blank at index 0.

**Manifests built:** data/manifests/nust_uhwr_{train,val,test}.csv
**8,483 / 1,060 / 1,061 = 10,604 rows.** 04745.jpg excluded from val as decided.
Both text_raw and text_normalized are stored, so the normalization decision can be
revisited without re-reading the dataset. Paths are stored relative with forward
slashes so the same manifest works locally on Windows and in Colab on Linux.
Verified: 0 nulls, all image paths resolve, all heights 64, widths 200-2170.

**Vocabulary built from the TRAIN split only: 109 characters, CTC output size 110.**
116 raw characters became 109 because NFKC expanded the 3 presentation forms and
4 Arabic variants folded into letters that already existed. Encode/decode
round-trips losslessly.

**Important result: 0 characters appear only in validation or test.** Building the
vocabulary from train alone therefore costs nothing here - there is no
vocabulary-induced CER floor for the CRNN. This was worth measuring rather than
assuming, since such a floor would apply to the CRNN but not to the VLM.

**Not done yet:** no model code, no training, no printed data.

---

## 2026-11-02 - Step 3: CRNN implemented, tiny overfit test PASSED

**Scope decision by the researcher:** the licence enquiry is not a blocker. The
work is local experimentation and a local demo, not dataset redistribution, so
Synthetic-R-Urdu use is low risk. The enquiry draft is kept for if and when the
thesis is submitted or the work is published. Printed data download deferred;
CRNN is being built on handwritten data first.

**Sequence length verified before writing the model, not assumed.** CTC needs
T >= label length + one frame per pair of identical adjacent characters. Measured
over all 10,604 lines:

| Width downsampling | T range | Violations | Smallest margin |
| --- | --- | --- | --- |
| W/2 | 100-1085 | 0 | 79 frames |
| W/4 | 50-542 | 0 | 27 frames |
| W/8 | 25-271 | 59 | -21 frames |

W/8 would make the loss infinite for 59 samples. **W/4 chosen** as the most
aggressive safe option. LineImageDataset re-checks this per row at load time.

**Created:**

- src/crnn/model.py - CNN -> BiLSTM -> CTC head. Height 64 collapses to 1, width
  to W/4. Also supports height 32 for the printed data later.
  **8,761,710 parameters.** Output shapes verified at widths 200/374/912/2170.
- src/crnn/dataset.py - manifest-backed dataset, per-batch width padding with the
  BACKGROUND value (not zero: these are dark-on-light images, so zero padding
  would paste black blocks onto short lines), and true per-sample frame counts.
- src/crnn/decode.py - greedy CTC decoding only, deliberately. A beam search with
  an external language model would lower CRNN error, but the VLM already contains
  a language model; adding one to a single side would measure language modelling
  rather than recognition. Stated in the results.
- scripts/overfit_test.py - the pipeline sanity check.

**Bug found and fixed in the shared metrics code.** The first overfit run crashed:
jiwer's RemoveEmptyStrings transform drops empty *sentences* from the list, so
when the freshly initialised model predicted "" for some samples the references
and hypotheses stopped aligning (8 versus 1). Removed that transform; jiwer then
correctly scores an empty hypothesis as all-deletions. **Four regression tests
added. Test suite now 67 assertions, all passing.** This is exactly the class of
bug a tiny overfit test exists to catch, and it would have silently corrupted
every reported number had it only appeared later.

**Overfit test result: PASSED.**
8 narrowest training samples, 300 steps, AdamW lr 1e-3, seed 42, CPU.

| Step | Loss | CER |
| --- | --- | --- |
| 1 | 8.4727 | 0.9708 |
| 50 | 2.9389 | 1.0000 |
| 100 | 2.1222 | 1.0000 |
| 125 | 1.1536 | 0.5693 |
| 150 | 0.2446 | 0.1642 |
| 200 | 0.0129 | 0.0000 |
| 300 | 0.0036 | 0.0000 |

Final: CER 0.0000, WER 0.0000, **8/8 exact matches**, 384 s wall clock.

The CER plateau at 1.0 through step ~100 while loss fell is normal CTC behaviour:
the model first learns to emit blanks everywhere, which lowers loss without
producing any output, and only then starts emitting characters.

**This proves the pipeline can learn. It says nothing about generalisation** - the
model memorised 8 images, which was the intent.

**Compute evidence for moving to Colab.** 384 s for 300 steps on 8 *narrow* images
is about 1.3 s/step on 4 CPU cores. Median width is 911 px against roughly 300 px
here, so realistic steps will be several times slower. A rough estimate for the
full 8,483-sample training split at batch 16 is on the order of half an hour per
epoch on this CPU, so a real run is tens of hours. GPU training in Colab is
required, as planned. This is an estimate from one measurement, not a benchmark.

**Not done yet:** no real training run, no validation loop, no checkpointing,
no printed data, no VLM.

---

## 2026-11-07 - Step 4: training, evaluation and demo scripts; local smoke run

**Created:**

- configs/crnn_handwritten.yaml - every result-affecting setting in one place.
- src/crnn/train.py - training loop, per-epoch validation, checkpointing, CSV log.
- src/crnn/evaluate.py - held-out split evaluation with latency and per-sample CER.
- scripts/predict_image.py - single-image demo (NOT part of the evaluation).
- notebooks/01_colab_crnn_training.ipynb - full GPU run, 25 cells.

**Design points worth recording:**

- train.py never opens the test manifest. Only train and val are loaded, and the
  best checkpoint is selected on validation CER alone.
- Checkpoints store the config, vocabulary, seed, epoch and metrics, so a saved
  model carries the settings that produced it.
- evaluate.py takes the vocabulary from the checkpoint rather than rebuilding it
  from the manifests. A vocabulary that drifted since training would decode to the
  wrong characters silently, since output indices are fixed at training time.
- CTC loss is computed in float32 even under AMP; it sums many log probabilities
  and is unstable in half precision.
- Latency is measured at batch size 1 and reported with the batch size and device
  stated, because a per-image time taken from a large batch is not comparable.

**Local smoke run: `--limit-train 300 --limit-val 100 --epochs 2 --batch-size 8`**

| Epoch | train_loss | val_loss | val_CER | val_WER | train_s | val_s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.6920 | 3.2535 | 1.0000 | 1.0000 | 372.2 | 48.0 |
| 2 | 3.2095 | 3.3110 | 1.0000 | 1.0000 | 336.5 | 36.5 |

Exit code 0. **CER 1.0 is the expected outcome here, not a failure.** Inspecting
the saved predictions confirms the cause: 100 of 100 validation predictions are
completely empty, so the model is still in the all-blanks phase that CTC passes
through before it starts emitting characters. The overfit test needed about 125
steps to leave that phase on 8 repeated samples; this run did 76 steps on 300
varied ones, which is nowhere near enough. The purpose of the run was to verify
the loop, validation, checkpointing and logging, and all of those worked.

**Also verified mechanically with that checkpoint:**

- evaluate.py on the val split (NOT test): metrics, edit counts (2,084 deletions
  against 2,084 reference characters, consistent with empty predictions), latency,
  throughput, worst-sample listing, CSV and JSON output.
- predict_image.py on a real line image, and on a synthetic 12-line page, where
  the aspect-ratio guard fired as intended: "aspect ratio is 1.3 ... This looks
  like a paragraph or a page, which this model cannot read."

**CPU timing, and why the real run goes to Colab.** 372 s for 38 steps at batch 8
is about 9.8 s/step. The full training split is 8,483 samples, which at batch 16
is 530 steps per epoch with roughly twice the work per step, so on the order of
3 hours per epoch and around 88 hours for 30 epochs on this CPU. An estimate from
one measurement, not a benchmark, but the conclusion is not marginal.

**Still not done:** no real training run, so there is no usable model yet; test
split still untouched; no printed data; no VLM.

---

## 2026-11-07 - Local demo run on CPU (not a research result)

Purpose: give the researcher a checkpoint that produces *something*, so the
single-image demo script can be tried by hand. **Not a reportable result.**

`--limit-train 1000 --limit-val 100 --epochs 10 --batch-size 8 --lr 0.001`
(lr raised from the config's 3e-4, which is too slow to leave the blank phase
within a CPU time budget.)

| Epoch | train_loss | val_loss | val_CER | val_WER |
| --- | --- | --- | --- | --- |
| 1 | 3.5284 | 3.6379 | 1.0000 | 1.0000 |
| 5 | 3.0293 | 5.6080 | 0.9814 | 1.0000 |
| 8 | 2.9355 | 6.0604 | 0.9781 | 1.0000 |
| 9 | 2.9293 | 2.9399 | 0.8305 | 1.0026 |
| 10 | 2.9149 | 2.9350 | **0.8143** | 1.0044 |

Total 6,637 s (1.84 hours) on CPU. Exit code 0.

**The model left the all-blanks phase**: 0 of 100 validation predictions are now
empty, against 100 of 100 in the earlier smoke run. That is the only thing this
run demonstrates.

**What it actually predicts** is the most frequent character and a rough word
rhythm, nothing more:

    ref : میں ہم یہ جنگ جیت سکتے ہیں لیکن اس کیلئے حکمت عملی تبدیل
    pred: ک   ک ک ک ک ک ک ک ک

CER 0.81 and WER slightly above 1.0 (it inserts more word-like tokens than it
gets right) describe exactly that. This is the expected second stage of CTC
learning: blanks, then the dominant character, then real characters.

**Scale of the gap.** This run did about 1,250 optimiser steps. The planned Colab
run is 8,483 samples at batch 16 for 30 epochs, roughly 16,000 steps - more than
ten times as many, on eight times the data. CPU training is not a slower route to
the same answer within any practical budget.

Checkpoint kept at outputs/checkpoints/local_demo_best.pt for demo use only. It
must never appear in a results table.

---

## 2026-11-08 - First full GPU run PLATEAUED; two causes found, one disproved

**Run `crnn_handwritten`:** 30 epochs, Tesla T4, batch 16, lr 3e-4, AMP on,
random batching. Best val CER 0.7258 at epoch 27. Demo output on a real line was
`ک ک ک کے کے کک ک کے` - the dominant character and a word rhythm, nothing more.

**The log showed it was stuck, not slow:**

| Epoch | train_loss |
| --- | --- |
| 3 | 2.8899 |
| 10 | 2.8520 |
| 20 | 2.8509 |
| 30 | 2.8396 |

0.05 of loss over 27 epochs. Train and validation loss were both ~2.85, so this
is not overfitting - the model simply stopped learning.

### Cause 1: width padding polluting BatchNorm - REAL, but NOT the plateau

Widths run 200-2,170 px. With random batching, **33.7% of every batch tensor was
blank padding**. CTC ignores padding via `input_lengths`; BatchNorm does not, and
computes its statistics over it, with the padding fraction varying per batch.

`WidthBucketSampler` added (`src/crnn/dataset.py`) and wired into `train.py`.
Padding 33.7% -> 0.2%. The earlier tiny overfit test had passed only because it
used the eight narrowest images, where padding is negligible - it masked this.

**Diagnostic run `diag`:** bucketed, lr 1e-3, AMP off, 5 epochs, full data.

| Epoch | old run (random, 3e-4, AMP) | diag (bucketed, 1e-3, no AMP) |
| --- | --- | --- |
| 3 | 2.8899 / CER 0.797 | 2.9926 / CER 0.906 |
| 4 | 2.8810 / CER 0.782 | 2.9206 / CER 0.776 |
| 5 | **2.8684** / CER 0.781 | **2.8978** / CER 0.851 |

**The fix did not help.** At matched epochs the bucketed run is marginally worse.
Bucketing remains correct and keeps 33.7% of compute from being wasted, but it was
not the cause of the plateau. Recorded as a disproved hypothesis.

### Cause 2: inputs were never standardised - found by measurement

Pixel statistics over all 8,483 **training** images (515,685,248 pixels; val and
test deliberately not touched):

| Statistic | Value | Wanted |
| --- | --- | --- |
| mean | **0.953208** | ~0 |
| std | **0.186242** | ~1 |
| pixels above 0.9 | **93%** | - |

The network was being fed an almost-constant 0.95, with the ink carrying all the
signal in about 7% of pixels. This model's first convolution has **no BatchNorm**
after it (as in the original CRNN design), so nothing downstream corrects it.

**Fix applied.** `LineImageDataset` now standardises with the measured training
statistics, and padding is expressed in the same space (white becomes +0.2512, not
1.0) so padded columns do not read as a large positive signal.
`scripts/predict_image.py` normalises identically - a mismatch there would produce
nonsense silently.

Verified on a real batch: input mean/std now **0.0566 / 0.8830**, was 0.953/0.186.

**Checkpoint compatibility:** every checkpoint trained before this change expects
unnormalised input and is now invalid. `crnn_handwritten_best.pt`, `diag_best.pt`,
`local_demo_best.pt`, `bucket_check_best.pt`, `smoke_local_best.pt` must all be
discarded, not re-used.

**Not yet proven.** This is a well-founded fix from measured evidence, but it has
not been shown to lift the plateau. The next diagnostic must confirm that train
loss goes below 2.8 before any full run is spent.

---

## 2026-11-12 - ROOT CAUSE FOUND: images must be mirrored for CTC

**The plateau is solved.** Every run before this one stalled near CER 0.75
regardless of learning rate, normalisation, batching or mixed precision. The cause
was none of those.

### The cause

Urdu is written right to left, so the **first** character of a transcription is at
the **right-hand** end of the image. The CNN scans left to right, so its first
feature frame covers the **last** character of the string.

CTC aligns a target to the input **monotonically**: character i must align at or
after character i-1. With an unflipped Urdu line that alignment runs backwards. A
BiLSTM can in principle buffer the whole line and emit it reversed, which is why
the model was not completely dead, but it is enormously harder - in practice the
model only ever learned the marginal character distribution.

**Orientation verified by looking, not reasoning.** Cropping `07955.jpg`
(transcription `کے والدین کے گناہ بخش دئیے جائیں گے اور فرشتوں سے کہا جائے گا`):

| Crop | Content |
| --- | --- |
| right 32% | `کے والدین کے گناہ بخش` - the **first** characters |
| left 32% | `کہا جائے گا` - the **last** characters |

### The evidence

Identical seed, data, and budget. 1,000 training samples, 60 epochs, lr 1e-3,
GroupNorm, width-bucketed. Only the flip differs.

| Epoch | no flip, train_loss | **flip**, train_loss | no flip, val CER | **flip**, val CER |
| --- | --- | --- | --- | --- |
| 30 | 2.9229 | 2.9042 | 0.9717 | 0.7653 |
| 40 | 2.9523 | 2.4477 | 0.8889 | 0.6055 |
| 50 | 3.0377 | 1.0320 | 0.7214 | 0.3420 |
| 60 | **2.9384** | **0.4412** | **0.6999** | **0.2677** |

The unflipped arm never leaves the plateau in 60 epochs. The flipped arm breaks
out at about epoch 36 and keeps falling; at epoch 60 its loss and validation CER
were both still dropping, and validation loss (1.05) was still falling too, so it
had not begun to overfit.

**This is the first run in the project where the model actually reads.**

### A false negative worth recording

An earlier 5-epoch full-data comparison came out *against* flipping - CER 0.9816
flipped versus 0.7734 unflipped - and I nearly reverted on the strength of it. At
5 epochs neither arm was reading; both were emitting the commonest character and a
word rhythm. The comparison measured how quickly each settles into that
degenerate solution, not reading ability. **A diagnostic run must be long enough
to reach the regime it claims to measure.**

### Hypotheses tested and rejected along the way

All three were real improvements and are kept, but none caused the plateau:

| Change | Why it was suspected | Verdict |
| --- | --- | --- |
| Width bucketing | 33.7% of each batch tensor was padding, folded into BatchNorm statistics | real waste, fixed; bucketed and random arms matched epoch for epoch |
| Input standardisation | measured mean 0.953, std 0.186, 93% of pixels near-white | real, fixed; plateau unchanged |
| GroupNorm instead of BatchNorm | train/eval output differed by 1.43e-01 on an untrained model | real, fixed; now 0.00e+00; plateau unchanged |

### Also fixed

`train.py` gained `--checkpoints-dir` and `--metrics-dir`. Checkpoints can now be
written straight to mounted Drive every epoch instead of being copied after
training, which is what cost an earlier 30-epoch run when the session died.

---

## 2026-11-14 - CRNN handwritten baseline COMPLETE: test CER 0.1068

**First reportable result of the project.**

Run `crnn_handwritten`, Tesla T4, 30 epochs, batch 16, lr 1e-3, GroupNorm,
width-bucketed batching, images mirrored left-to-right, greedy CTC decoding with
no external language model. Checkpoint selected on validation CER.

### Held-out test split, evaluated once

| Metric | Value |
| --- | --- |
| Samples | 1,061 (official test split, untouched during training) |
| **CER** | **0.1068** (raw 0.1068) |
| **WER** | **0.3829** (raw 0.3829) |
| Exact line matches | 44 / 1,061 |
| Character S / D / I | 2,642 / 2,076 / 1,233 over 55,730 reference characters |
| Word S / D / I | 3,651 / 545 / 473 over 12,195 reference words |
| Parameters | 8,763,630 |
| Checkpoint epoch | 30, validation CER 0.1077 |

Normalized and raw scores are identical to four decimal places, so the
normalization choices are not doing the work - the result stands on either.

Validation CER 0.1077 against test CER 0.1068: the two agree closely, so model
selection did not overfit the validation split.

**Context.** The dataset's own paper (Zia, Ul-Hasan, Shafait, NCA 2021,
DOI 10.1007/s00521-021-06498-2) reports 5.28% CER, but with n-gram language
modelling. This baseline uses greedy decoding and no language model, by design:
the VLM it will be compared against already contains a language model, and adding
one to a single side would measure language modelling rather than recognition.

### Caveats to carry into the comparison

1. **Latency was measured on CPU** (371.2 ms/image at batch size 1), because the
   Colab session had no GPU at evaluation time. CER and WER are unaffected, but
   the latency figure is **not comparable** with a GPU-measured VLM number and
   must be re-measured on GPU before the comparison table is written.
2. **Peak GPU memory for inference was not captured** in this run, for the same
   reason. Also needs a GPU re-measurement.
3. **Training stopped at 30 epochs** while validation CER was still improving. The
   1,000-sample A/B run was still improving at epoch 60, so a longer run would
   likely do better. Any such run must be selected on validation only, and if test
   is re-scored afterwards both numbers must be reported.

### Error analysis - a dataset finding, not a model finding

Two of the five worst samples are not model errors:

| Image | Reference | Prediction |
| --- | --- | --- |
| 02786.jpg | منصوبہ کی تکمیل کی جانب نہیں بڑھ سکا۔ ایران نے اپنے | اوراب بھی محبت اور دوستی کا پیغام دیا انبوں نے کہا کر ہم |
| 02792.jpg | کے مطابق پاکستان کا مرکزی بینک سابقہ دور حکومت کے مقابلے میں | شرکت کی جا سکے۔ خیر پورایو رورپورٹ) چونڈ کے قرب تریلر کی |

The predictions are **fluent, coherent Urdu that is completely unrelated to the
reference**. A CTC model with no language model cannot invent coherent sentences;
to produce that text it must be reading something. The likely explanation is that
these two records are **mislabelled** - the image does not match its
transcription, the same defect already confirmed for `04745.jpg`.

**To do:** open 02786.jpg and 02792.jpg and check. If confirmed, record them in
the dataset card. Note they are in the **test** split, so they must be reported
rather than quietly removed - removing samples after seeing the score is not
allowed.

The other three worst samples are genuine model errors and show the expected
failure mode: broadly correct shape and word rhythm with character-level mistakes.

---

## 2026-11-15 - Demo web app built outside this repository (not a research result)

At the user's explicit request, a small demo web app was built for showing the
trained CRNN reading an image. `CLAUDE.md` rule 7 forbids a frontend or backend
**in this repository**, so it lives entirely outside it, at
`E:\alqama_nust\urdu-ocr-demo`, and is not a git repository. Nothing in this
repository changed.

It is a **demonstration only**. Every number in the thesis still comes from
`src/crnn/evaluate.py` over an official split. The app reports a per-request
latency, which is not comparable with anything: it includes PIL decoding and
resizing and is measured on CPU.

**What it is.** FastAPI serving both `/api` and a React app on one port, so there
is one process and no CORS. React 18 + antd 5 + `react-image-crop` (free-form
selection; a line crop needs an arbitrary aspect ratio, so a fixed-ratio cropper
is unsuitable), built with Vite. The crop is done in the browser and only the
selected area is uploaded. A plain-HTML page is kept as a fallback for when the
React app has not been built.

**The one thing that mattered technically.** The app *imports* `src/crnn` and
`src/data` from this repository rather than copying any preprocessing. A drift
between demo preprocessing and training preprocessing does not raise an error -
it silently returns fluent nonsense, the same failure mode as the un-mirrored
images of 2026-11-12. Whether to mirror is read from the checkpoint's own config,
never chosen by the app.

**Verified** against a throwaway untrained checkpoint (written to a scratch
directory, never to `outputs/checkpoints/`, and deleted afterwards):

| Check | Result |
| --- | --- |
| Tensor parity with `LineImageDataset` | identical to the bit, maxdiff 0.00e+00, 3 images |
| Browser-style RGBA PNG crop vs the original JPEG | identical prediction |
| Page-like image (aspect 2.3) | warning raised, still runs |
| Non-image upload / missing field / missing checkpoint | 400 / 422 / 503, each with an actionable message |
| Every React component server-rendered (`npm run smoke`) | 6/6 render, no warnings |

The RGBA check matters because the crop canvas produces RGBA PNGs rather than the
user's original JPEG. The canvas is painted white before drawing: a canvas starts
transparent, and `convert("L")` on a transparent PNG yields **black**, which would
invert the ink/paper polarity the model was trained on.

**Not done:** the app was never run against the real trained checkpoint, because
`crnn_handwritten_best.pt` is still only on Google Drive and not on this machine.
The user will download it and test the app themselves.

## 2026-11-15 - Out-of-domain input: the model does not read phone photos

The user photographed a ruled notebook page of Urdu number words (81-100) with a
phone, cropped single lines in the demo app, and every line came back as
nonsense. Diagnosed; this is a **generalization limit of the model**, and it
belongs in threats to validity.

**The app was ruled out first.** On training image `07955.jpg` the live app
predicts `کے والدین کے گناہ بخش ریے جائیں گے اور فرشوں سے کہا جائے گا` against the
reference `کے والدین کے گناہ بخش دئیے جائیں گے اور فرشتوں سے کہا جائے گا` - two
character errors. Six random **test** images scored through `src/evaluation`
gave CER 0.1108, against the recorded 0.1068 over all 1,061. The app reads the
checkpoint correctly.

**Why the photo fails.** It differs from NUST-UHWR on every axis at once:

| | NUST-UHWR | the photo |
| --- | --- | --- |
| capture | scan | phone camera, angled |
| background | near-white, plain | grey, ruled, shadowed |
| ink | dark | mid-blue |
| over the text | nothing | a semi-transparent watermark logo |
| line height | 64 px native | 20-50 px, then upscaled |

The resolution point is quantifiable. A line is resized to 64 px tall and the
CNN emits one frame per 4 px of width. The user's crop, 319x50, becomes 408 px
wide: about 100 frames for roughly 30 characters, near 3 frames per character.
A dataset line of comparable text is around 1,000 px wide, near 7 frames per
character. **The photo gives the model about half the horizontal evidence per
character that it was trained on.**

**What recovers part of it.** A preprocessing sweep over three lines (autocontrast,
red channel, unsharp, Otsu, adaptive threshold, 3x upscale, and combinations).
Autocontrast is the best general choice and Otsu is better on ruled paper; no
variant approaches in-domain accuracy. Example, the line reading
`پچانوے چھیانوے ستانوے اٹھانوے`:

| mode | prediction |
| --- | --- |
| as uploaded | `پیجمانو چھیانو سہے تا و ہے ٹھ کرن` |
| autocontrast | `بجانوے چھیانوتےستانو نے ٹھانوے` |
| Otsu | `پچانو سیے چھبانوے ستانو ٹھانو` |

Recognisably the right words, with character errors - not the noise the raw
photo produces. Upscaling before the model's own resize changed nothing, which
is consistent with the information simply not being in the pixels.

**Decision.** The demo app gains an optional clean-up (`preprocess` = `none` |
`photo` | `high-contrast`). Effect on clean data, measured over 40 **validation**
images - validation, not test, because this is a decision:

| mode | CER | WER |
| --- | --- | --- |
| none | 0.0953 | 0.3625 |
| photo (autocontrast) | 0.0948 | 0.3539 |

No harm, within noise at n=40. The default stays `none`, which is bit-identical
to what `src/crnn/evaluate.py` feeds the model, so the demo's default still
matches the reported results. Nothing in this repository changed.

**For the thesis.** The reported CER 0.1068 is an in-domain figure on the
official NUST-UHWR test split. It does not describe performance on photographs,
other writers, other paper or other capture conditions, and this run is concrete
evidence of that gap. The same caveat will apply to the VLM, which is why both
models must be shown the same inputs.

## 2026-11-22 - Printed domain started: UTRSet-Real replaces Synthetic-R-Urdu

Experiment group 1 (CRNN on printed Urdu) was begun. The printed dataset was
changed, the pipeline was extended to handle it, and the tiny overfit test
passed. **No training result yet** - the real run is on Colab.

### Why the dataset changed

The recorded choice was IIIT Synthetic-R-Urdu (word level). Two things against it:

1. **It cannot be downloaded.** `ilocr.iiit.ac.in` answers and 302-redirects every
   download to `cdn.iiit.ac.in` (14.139.82.19), which answers nothing - not ping,
   not port 80, not port 443. Checked repeatedly, with and without the sandbox,
   while github.com answered normally from the same shell. The CDN is down or
   blocked, not misconfigured on our side.
2. **It states no licence at all**, and this repository is public. That was
   already open issue 4.

Alternatives verified from their official pages, not from memory:

| | Synthetic-R-Urdu | UTRSet | RAVI |
| --- | --- | --- | --- |
| granularity | word | **line** | word |
| size | 587k words | 11k real + 20k synth lines | 99k words |
| licence | **none stated** | CC BY-NC-SA 4.0, academic | CC BY 4.0 |
| real or synthetic | synthetic | **real + synthetic** | synthetic |
| downloadable | no | yes | yes |

The user chose **UTRSet-Real**. This reopens a decision recorded in CLAUDE.md
("printed stays word-level"), deliberately and with the user's agreement.

**What the change buys.** The granularity mismatch flagged as unresolved in the
dataset card disappears: printed and handwritten are now both line-level, both at
input height 64. The printed side is now **real scanned text** rather than
synthetic, which is a stronger claim. And the licence is stated.

**What it costs.** Far less printed data than 587k words, and a non-commercial
licence that the trained weights inherit.

### Audit findings (full detail in reports/dataset_card.md)

- 11,161 images; shipped splits train 9,065 / test 2,096; **no validation split**
- The ground truth is **not reliably tab-separated**: 18 training lines use a
  space, and 12 labels contain a stray tab. A tab split mis-parses 30 records and
  reports 12 images as "missing". Parsing the file name as the first
  whitespace-delimited token reads all 11,161 with none missing.
- The authors split **by book** - 108 against 23, no book in both.
- Heights are **not fixed**: 322 distinct heights in train. The loader must resize.
- 0 duplicate images across train/test; 30 shared transcriptions, mostly numerals.
- 0 characters appear in test but not train.

### Decisions taken, with their reasons

1. **Validation carved by book, not by line**, 12 books, 986 lines, fixed seed 42.
   Lines from one page share a scan, a font and a typesetter; a line-level split
   would make validation optimistic.
2. **Input height 64**, the same as handwritten, so the two CRNNs differ in their
   data and not in their input resolution. (Synthetic-R-Urdu would have forced 32.)
3. **Ten training records excluded**, each too narrow at height 64 to give CTC
   enough frames - the loss would be infinite. Five are not text lines at all:
   they are taller than they are wide. None is in test, so the test figure stays
   over the full official 2,096 lines.
4. **Per-dataset pixel statistics.** Measured over the 8,069 training images only:
   mean **0.570364**, std **0.195030**, against 0.953208 / 0.186242 for
   handwritten. These are scans of old books on grey paper - only 4.3% of pixels
   are brighter than 200/255. Padding uses the modal pixel, **0.714**, not white.
5. **UTRSet-Synth downloaded but not used.** Giving the CRNN 20k extra synthetic
   lines that the VLM will not get would measure training data, not models.

### Code changes

- `src/data/prepare_dataset.py`: a reader registry, the UTRSet-Real parser, the
  by-book validation carve, and exclusions that may be declared for any split.
- `src/crnn/dataset.py`: opt-in `resize_to_height`, a configurable
  `background_value`, and `effective_width()` so frame counts and width buckets
  are computed from the resized width. Default off, so the handwritten run is
  unchanged and still reproducible.
- `src/crnn/train.py`: `dataset_kwargs()` - one definition of the loader settings.
  `src/crnn/evaluate.py` imports it rather than keeping its own copy, because
  preprocessing that differs between training and evaluation does not raise an
  error, it silently scores a model on inputs it never saw.
- `scripts/overfit_test.py`: takes `--config`, so it tests the real preprocessing.
- `configs/crnn_printed.yaml`, `notebooks/02_colab_crnn_printed.ipynb` added. The
  notebook writes checkpoints **straight to Drive** every epoch, which closes
  open issue 3.

### Verification so far

| check | result |
| --- | --- |
| manifests | train 8,069 / val 986 / test 2,096 = 11,151 |
| vocabulary | 151 chars, 152 CTC outputs, **0 CER floor** |
| `scripts/test_evaluation.py` | 67 passed, 0 failed |
| tiny overfit, 8 samples, 300 steps, printed config | **PASSED** - loss 33.48 -> 0.0044, CER 0.0000, 8/8 exact |
| 2-epoch smoke, 200 train / 50 val, CPU | ran clean; padding 65.9% -> 12.8% by bucketing; val CER 1.0000 |

The smoke run's CER 1.0000 is **expected, not a failure**: two epochs over 200
samples never leaves the all-blanks phase. It tests the machinery only - the same
lesson as 2026-11-12, that a diagnostic must be long enough to reach the regime it
claims to measure. Its checkpoints were deleted.

**Next:** run `notebooks/02_colab_crnn_printed.ipynb` on a Colab T4. Nothing may
be reported for the printed domain until that finishes.

## 2026-11-28 - CRNN printed baseline COMPLETE: test CER 0.1002, WER 0.3908

Experiment group 1 is finished. Run on Colab, **Tesla T4 (15.6 GB)**, from commit
`e29649b`, config `configs/crnn_printed.yaml`, notebook
`notebooks/02_colab_crnn_printed.ipynb`.

The Colab build reproduced the local one exactly: train 8,069 / val 986 /
test 2,096, the same 10 exclusions, the same 12 held-out books, 152 CTC outputs,
CER floor 0.0000. The by-book validation carve is therefore deterministic across
machines, as intended.

### Training

30 epochs, **1,785.6 s (29.8 min)**, peak GPU memory **2,827 MB**, mixed
precision on, width bucketing cut padding from 45.2% to **0.3%**.

| | |
| --- | --- |
| best epoch | **23** |
| best val CER | **0.0915** |
| best val WER | 0.3808 |

Validation CER fell steeply to epoch 9, improved slowly to epoch 23, then drifted
sideways and worsened at epoch 30 (0.1097) while training loss kept falling to
0.0382 - ordinary overfitting. **30 epochs was enough here**, unlike the
handwritten run which was still improving when it stopped.

### Test - measured once, on the official 2,096-line split

| | |
| --- | --- |
| **CER** | **0.1002** (raw 0.1002) |
| **WER** | **0.3908** (raw 0.3908) |
| characters | S=3,671 D=3,868 I=2,360 H=91,296, ref_len=98,835 |
| words | S=6,223 D=1,031 I=1,066 H=14,034, ref_len=21,288 |
| exact matches | 215 / 2,096 |
| parameters | 8,785,176 |
| latency | **12.7 ms/image**, batch 1, **on T4** |
| throughput | 127.8 images/s at batch 16 |

Greedy decoding, no language model. Normalized and raw scores agree to five
decimal places, which is expected: this corpus is already in Urdu forms, so
normalization changes almost nothing.

Deletions slightly exceed substitutions (3,868 against 3,671), so the model more
often drops a character than reads it wrongly.

### The five worst samples are all very short lines

`۸` read as `۱۹`; `پیپس` as `یگ گیتداا`; `1` as `۴2`; `کتاب` as `س ےمتا`;
`ٹیکس` as `نگگگش`. Every one is a fragment of one or two words - page numbers,
headers, captions. CER is a ratio, so a reference of one character scores 2.0
from a two-character prediction. **This is a property of the metric on short
references, not a distinct failure mode**, and the corpus-aggregated CER already
weights these correctly. Worth a sentence in the write-up, no more.

### Both CRNN baselines, side by side

| | printed (UTRSet-Real) | handwritten (NUST-UHWR) |
| --- | --- | --- |
| test CER | **0.1002** | **0.1068** |
| test WER | **0.3908** | **0.3829** |
| test lines | 2,096 | 1,061 |
| best val CER | 0.0915 (epoch 23) | 0.1077 (epoch 30) |
| training time | 29.8 min, T4 | see 2026-11-14 |
| parameters | 8,785,176 | 8,763,630 |
| latency, batch 1 | 12.7 ms (**T4**) | 371.2 ms (**CPU**) |

**These two numbers must not be presented as a comparison.** They are different
corpora - real printed books against handwritten pages - with different writers,
different noise and different test-set sizes. The table above states which is
which, and the thesis compares CRNN against VLM *within* each domain. That the
two CERs land within 0.7 points of each other is a coincidence of two datasets,
not a finding.

### A bug this run exposed

`src/crnn/evaluate.py` hardcoded `"domain": "handwritten"` in the metrics JSON,
so `crnn_printed_test.json` was written claiming the printed run was
handwritten. CER and WER are unaffected - the field is a label - but it would
have reached a results table unnoticed. Now read from the manifest, which carries
`domain` and `granularity` per row. The JSON on Drive still has the wrong label
and should be regenerated, or corrected by hand against this entry.

### Still outstanding

**Latency is not yet comparable between the two domains.** The printed figure is
12.7 ms on a T4; the handwritten one is 371.2 ms on CPU. The handwritten
checkpoint must be re-evaluated on a GPU to get a comparable number. Re-running
`evaluate.py` on the handwritten test split is **not** a second look at test data
in any meaningful sense: the checkpoint is frozen, decoding is deterministic, and
CER must come back as exactly 0.1068. **If it does not, something is wrong and
that is itself worth knowing.**

---

## 2026-11-29 - Semester-project submissions written: Introduction and Literature Review (.docx)

Not a research result. Two Word documents were written for the course
submission portal, which requires `.docx`:

| File | Pages | Words | Content |
| --- | --- | --- | --- |
| `reports/semester_submission/Chapter1_Introduction.docx` | 11 | ~3,540 | background, script difficulties, problem statement, 5 RQs, 6 objectives, scope, significance, methodology overview with Tables 1.2 (experiment groups) and 1.3 (CRNN baselines), report organization, 20 references |
| `reports/semester_submission/Chapter2_Literature_Review.docx` | 15 | ~6,000 | script, printed Urdu OCR history, CRNN+CTC foundations, Urdu handwriting, transformer/pre-trained OCR, VLMs and their OCR ability, PEFT, datasets (Table 2.1), evaluation and fairness, research gap (Table 2.2), 42 references |

**Every number in them comes from this log or `reports/dataset_card.md`**: the
two test CER/WER figures, the split counts, the exclusions, the parameter counts,
the training time, the licences. The VLM is described as the next phase, not as
started.

**References were verified, not recalled.** Bibliographic data for the less
familiar items was checked against OpenAlex (Zia et al. 2022 NCA; Riaz et al.
2022 IJDAR; Ahmed et al. 2019 NCA), arXiv abstract pages (Yaqoob et al. 2026,
arXiv:2611.01635; Arif and Farid 2025, arXiv:2505.13943; Dey et al. 2025,
arXiv:2512.01348; Shaiq et al. 2022, arXiv:2206.04575; Qwen2.5-VL; olmOCR;
CC-OCR; OCRBench) and the Zenodo API (record title, creators, licence). OCRBench
is cited as arXiv:2305.07895 because its journal publication could not be
confirmed. Numerical claims quoted from other papers are limited to figures that
appear in their abstracts.

**Two directly relevant 2025-2026 papers surfaced** and are now in the review:
Yaqoob, Azfar and Khan (Nov 2026) benchmark VLMs zero-shot on UNHD handwriting,
and Arif and Farid (2025) fine-tune GPT-4o on Urdu newspaper text. Neither
fine-tunes an open-weights VLM or trains a CRNN on the same data, which is
exactly this project's gap. Worth re-reading before the VLM phase starts.

**Placeholders the user must fill before uploading:** registration number and
supervisor name on the title block of both files. The student name was taken
from the git author (`alqama.shuja@...`) and must be confirmed.

**How they were built.** `reports/semester_submission/build/` holds the
generator scripts (Node, `docx` 9.5.1; `references.js` is the single reference
database, numbered in order of first citation). `to_pdf.ps1` converts a chapter
to PDF through Microsoft Word for checking. Rendering was checked page by page.
No code under `src/` changed; `test_evaluation.py` was not affected.

---

## 2026-11-29 (later) - Submissions reframed as standalone documents; Project Report added

Corrects the entry above. The user rejected the "Chapter 1 / Chapter 2"
framing: these are standalone course submissions, not thesis chapters. Changes:

- **Renamed and reframed.** `Introduction.docx` (11 pages) and
  `Literature_Review.docx` (16 pages) replace the `Chapter*` files. No
  "Chapter" label anywhere; section numbers start at 1 in each file; the
  Introduction's "Organization of the Report" section (which listed chapters)
  was replaced by a short Summary. Tables are numbered 1, 2, 3 per document.
- **Student details filled in** on all title blocks, as given by the user:
  Alqama Bin Shuja, Registration Id 583270. Supervisor line is still blank.
- **Every reference now carries a link.** DOIs for 13 standard papers were
  resolved through the OpenAlex API and their titles matched before use; arXiv
  items link to their abstract pages; the Zenodo record and UTRNet repository
  link to their pages. OCRBench is still cited as arXiv:2305.07895.
- **New: `Project_Report.docx`** (18 pages, ~6,260 words), in the structure the
  instructor asked for: Overview; Background (short, pointing to the separate
  literature review); Methodology split into Data (sources, licences, audits,
  splits, exclusions, normalization evidence, vocabulary), Algorithm (layer
  table, GroupNorm and W/4 reasons, mirroring and CTC monotonicity, training
  settings, evaluation protocol) and Implementation (repository components,
  pipeline, fairness rules in code); Experiments and Results (sanity checks,
  the plateau diagnosis with the mirroring A/B table, both final runs, the test
  table with S/D/I, error analysis including the two likely-mislabelled test
  lines, out-of-domain check); Comparison (the two CRNN runs side by side with
  the explicit not-a-comparison caveat, published results on the same corpora
  and why they are not comparable, and the planned CRNN-vs-VLM table with VLM
  rows marked pending); Conclusion with limitations and next steps. It covers
  the CRNN work only, as the user asked, since that is what has been run.
  Figure 1 embeds one training line from each corpus
  (`010_005_22.jpg`, `07955.jpg`) with its transcription.
- **Facts stated as unknown rather than filled in:** the handwritten run's
  training time and peak GPU memory were never recorded and the report says so.

All three live in `reports/semester_submission/`; the generator scripts and a
README are in `reports/semester_submission/build/`. Nothing under `src/`
changed.

---

## 2026-11-30 - Printed run's per-epoch log recovered from the notebook output

The user pasted the full console output of the `crnn_printed` training cell
(Tesla T4, mixed precision, 8,069 train / 986 val, 152 CTC outputs, padding
45.2% -> 0.3%). The summary matches the 2026-11-28 entry exactly: best epoch 23,
val CER 0.0915, val WER 0.3808, total train time 1,785.6 s, peak GPU memory
2,827 MB. The per-epoch table had not been recorded anywhere, so it is kept
here; a CSV copy is at `outputs/metrics/crnn_printed_train_log_from_notebook.csv`
(gitignored, reconstructed from this output, so it lacks the per-epoch
`peak_memory_mb` column the script's own CSV has).

| epoch | train_loss | val_loss | val_CER | val_WER | train_s |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.5887 | 3.3187 | 1.0000 | 1.0000 | 58.9 |
| 2 | 3.2814 | 3.2242 | 1.0000 | 1.0000 | 56.7 |
| 3 | 2.7685 | 1.9724 | 0.5305 | 0.9554 | 58.1 |
| 4 | 1.4976 | 1.0467 | 0.2623 | 0.7142 | 59.6 |
| 5 | 0.9766 | 0.8174 | 0.2048 | 0.6285 | 60.6 |
| 6 | 0.7429 | 0.6486 | 0.1570 | 0.5394 | 59.7 |
| 7 | 0.6115 | 0.6194 | 0.1469 | 0.5213 | 60.6 |
| 8 | 0.5173 | 0.5331 | 0.1252 | 0.4669 | 59.5 |
| 9 | 0.4740 | 0.5237 | 0.1201 | 0.4493 | 60.5 |
| 10 | 0.4049 | 0.5484 | 0.1253 | 0.4618 | 59.9 |
| 11 | 0.3630 | 0.4702 | 0.1054 | 0.4186 | 59.5 |
| 12 | 0.3172 | 0.4874 | 0.1105 | 0.4267 | 59.9 |
| 13 | 0.2887 | 0.4779 | 0.1018 | 0.4089 | 59.5 |
| 14 | 0.2528 | 0.4522 | 0.0976 | 0.3937 | 60.4 |
| 15 | 0.2179 | 0.4610 | 0.0966 | 0.3957 | 61.1 |
| 16 | 0.2043 | 0.4929 | 0.0991 | 0.4042 | 59.7 |
| 17 | 0.1822 | 0.4841 | 0.0976 | 0.3918 | 59.7 |
| 18 | 0.1659 | 0.4776 | 0.0992 | 0.4025 | 59.7 |
| 19 | 0.1761 | 0.4659 | 0.0946 | 0.3904 | 59.2 |
| 20 | 0.1526 | 0.5206 | 0.1036 | 0.4095 | 60.5 |
| 21 | 0.1477 | 0.4938 | 0.0950 | 0.3880 | 58.5 |
| 22 | 0.1034 | 0.4975 | 0.0922 | 0.3804 | 58.7 |
| **23** | 0.0822 | 0.5080 | **0.0915** | 0.3808 | 60.0 |
| 24 | 0.0736 | 0.5295 | 0.0947 | 0.3887 | 61.2 |
| 25 | 0.0848 | 0.5381 | 0.0953 | 0.3911 | 59.3 |
| 26 | 0.0757 | 0.5811 | 0.1028 | 0.4126 | 59.2 |
| 27 | 0.1626 | 0.5201 | 0.0943 | 0.3847 | 58.9 |
| 28 | 0.0676 | 0.5387 | 0.0929 | 0.3816 | 58.6 |
| 29 | 0.0460 | 0.5563 | 0.0918 | 0.3795 | 58.8 |
| 30 | 0.0382 | 0.6784 | 0.1097 | 0.4297 | 58.9 |

What the curve shows, now with numbers: the all-blank stage lasts two epochs
(val CER 1.0000), the model breaks out at epoch 3, validation loss bottoms at
epoch 14 (0.4522) while validation CER keeps edging down to epoch 23, and from
epoch 24 validation loss climbs steadily to 0.6784 while training loss falls to
0.0382. The epoch-27 training-loss spike (0.1626) recovered within one epoch.
Epochs are a steady 59-61 s each.

Added to `Project_Report.docx` as Figure 2 (two panels: losses, validation
CER). **The handwritten run's per-epoch log and summary are still missing**;
the user is looking for `crnn_handwritten_train_summary.json` on Drive. Until
it is found, its training time and peak memory stay "not recorded".

---

## 2026-11-30 - Viva preparation document written (no code or results changed)

Added `reports/viva_prep_code_walkthrough.pdf`: a single-document walkthrough of
every source file for the oral defence, written in Roman Urdu at the user's
request. It covers, per file, what the code does, the design decision it
embodies, and **why the alternative was rejected** - plus a terminology section,
26 anticipated examiner questions with answers, a numbers-to-memorise table, and
the known weaknesses.

Source HTML is not committed; the PDF was rendered with headless Chrome
(`--print-to-pdf`) because Urdu requires HarfBuzz shaping, which ReportLab does
not do.

**No number in it is new.** Every figure was taken from this log, `docs/CRNN.md`,
`docs/VLM.md`, `reports/dataset_card.md`, the two configs, and the source
docstrings. Nothing was measured or re-run for it, and no code, config, manifest
or checkpoint was touched. The three open issues in `CLAUDE.md` (handwritten GPU
latency, the two suspect test records, the notebook checkpoint claim) are
restated there as outstanding, not as resolved.

**Addendum, same day.** An "Abbreviations — full forms" section was added to that
PDF at the user's request, expanding every short form the document and the thesis
use (CRNN, CTC, BiLSTM, NFKC, PEFT/LoRA/QLoRA, AMP, CC BY-NC-SA, ICDAR, and the
rest), plus the tensor-shape letters T/B/C/W/H/L. Two expansions were
**deliberately not invented**: "UHWR" is not spelled out on the Zenodo record and
"UTRSet" is not spelled out in the UTRNet paper, so both are documented as proper
names rather than guessed at. Final document: 20 pages.

## 2026-11-30 (second entry) - Code walkthrough document, replacing the summary one

The earlier `viva_prep_code_walkthrough.pdf` was the wrong document: the user
asked for the **code** explained and it contained no code, only conclusions and
anticipated questions. Rewritten as `reports/code_walkthrough.pdf` (34 pages):
the actual source of every file in chunks, each chunk followed by what it does
line by line, with the design decision and the rejected alternative attached to
the code that embodies it rather than collected in a separate section.

Boilerplate (argparse definitions, print statements, error strings) is omitted
and marked `...`; everything that affects a result is shown verbatim. A
Python-to-JavaScript table is included because the user's background is JS.

Still no new numbers, no code touched, no runs. The old summary PDF is left in
place pending the user's decision on whether to keep both.

## 2026-11-30 (third entry) - Introduction folded into the Project Report; two submission files, not three

The course portal has **two** upload slots, and the instructor's report outline
starts with "Overview/Intro". A standalone `Introduction.docx` (written
2026-11-29) was therefore one file too many. The user pointed this out.

**Change.** The Introduction is now **Section 1 of `Project_Report.docx`**:
1.1 Background and Motivation, 1.2 The Urdu Script (letter-form table),
1.3 Problem Statement, 1.4 Research Questions RQ1-RQ5, 1.5 Objectives,
1.6 Scope and Delimitations, 1.7 Significance, 1.8 Overview of the Work and
Structure of This Report (experiment-group table, main results, report map).
The old Introduction's "Methodology Overview and Progress" and "Summary"
sections were dropped because the report's Sections 3-6 already contain that
material. The report's Section 2 paragraph on why Nastaliq is hard was cut to a
pointer to 1.2. All tables renumbered by +1 (letter forms = Table 1, groups =
Table 2, ..., planned comparison = Table 14); figures unchanged. The Conclusion
gained one sentence mapping the finished work onto the research questions (CRNN
side of RQ1, RQ2, RQ4; nothing yet favours either family).

Result: `Project_Report.docx`, 25 pages, 8,528 words, 26 references, checked
page by page after Word-to-PDF conversion. **Deleted:** `Introduction.docx` and
`build/intro.js` (its content lives in `build/report.js`). `Literature_Review.docx`
untouched. No number changed; nothing was run or measured.

Submission mapping as understood: the portal's "Introduction" slot takes
`Project_Report.docx` (whose Section 1 is the Introduction), the "Literature
Review" slot takes `Literature_Review.docx`. Supervisor name is still blank in
both title blocks.

---

## 2026-12-08 - SCOPE CHANGE: handwritten domain removed; project is printed-only

**User decision** (given in this session, in the user's own words): drop the
handwritten side entirely and proceed with the VLM on printed only. The user
also pre-approved any downloads the VLM work needs, and stated the results will
only be run and shown, not published or redistributed (relevant to the
CC BY-NC-SA licence).

**What the study now is:** CRNN+CTC vs small VLM (zero-shot, then QLoRA
fine-tuned) on UTRSet-Real printed Urdu lines, one shared evaluation protocol.
Two experiment groups instead of four.

**Deleted from the repository** (all recoverable; the last commit containing
them is `feb170e`): `configs/crnn_handwritten.yaml`,
`data/manifests/nust_uhwr_{train,val,test}.csv`, `nust_uhwr_vocab.json`,
`nust_uhwr_build.json`, `notebooks/01_colab_crnn_training.ipynb`,
`scripts/audit_nust_uhwr.py`, `reports/dataset_audit_nust_uhwr.md`, and the
nust_uhwr reader/exclusions in `src/data/prepare_dataset.py`. The raw data in
`data/raw/nust_uhwr/` is gitignored and was left on disk; the user can delete it
to free ~0.5 GB. CLAUDE.md, README.md, docs/CRNN.md, docs/VLM.md and
reports/dataset_card.md were rewritten to the printed-only scope.

**Deliberately kept:** the `NUST_UHWR_PIXEL_*` constants in
`src/crnn/dataset.py` and their fallback in `train.dataset_kwargs()`. The
finished handwritten checkpoint (still served by the out-of-repo demo app at
`E:\alqama_nust\urdu-ocr-demo`) carries a config without explicit pixel keys and
standardises through those defaults; removing them would silently break it.

**The handwritten results are not erased, only out of scope.** Test CER 0.1068,
WER 0.3829 (2026-11-14 entry) remain true, measured numbers. They must not
appear in any results table of this study.

**Consequences recorded:**

1. The thesis title and research questions narrow to printed Urdu.
2. `reports/semester_submission/Project_Report.docx` and
   `Literature_Review.docx` (written 2026-11-29/30) describe the old four-group
   scope, the NUST-UHWR dataset and its results. They are now out of date with
   the project and need rewriting before any reuse. Logged as open issue 1 in
   CLAUDE.md.
3. The three handwritten-only open issues close as moot: the GPU latency
   re-measurement (the printed latency, 12.7 ms on a T4, is the comparison
   anchor now), the two suspect test labels 02786.jpg/02792.jpg, and the
   handwritten notebook's checkpoint-path claim (notebook deleted).
4. The out-of-domain generalization evidence (2026-11-15) was measured on the
   handwritten model. The caveat class still applies to the printed models, but
   any number quoted for it must say it came from the removed domain.

**Bug found and fixed during the removal:** `scripts/predict_image.py`
standardised EVERY checkpoint's input with the hardcoded NUST-UHWR pixel
statistics, so it would have produced silent nonsense with
`crnn_printed_best.pt` (mean 0.953 applied where 0.570 was trained). It now
takes pixel statistics and the flip setting from the checkpoint's own config via
`train.dataset_kwargs()`, the same path the demo app uses. Not a results bug:
no reported number came from that script.

**Also in this session's cleanup:** accidental junk edits in five `src/crnn`
files (stray whitespace and a pasted URL in `decode.py` that was a syntax error)
were reverted, not committed. `.gitignore` now actually ignores
`outputs/metrics/` - the 2026-11-30 entry said the recovered CSV there was
gitignored, which was the intent but not the fact until today.
`scripts/overfit_test.py` and `scripts/ab_test_flip.py` now default to
`utrset_real` with loader settings taken from `configs/crnn_printed.yaml`
(previously they defaulted to the deleted handwritten manifests).

**New measurement - normalization evidence on UTRSet-Real** (all 11,151
manifest records, `text_raw`): NFKC alone changes 101 raw labels; the ground
truth contains **no Arabic Presentation Forms** (U+FB50-FDFF, U+FE70-FEFF);
Arabic letter variants are common - U+0647 x498, U+064A x318, U+0624 x228,
U+0629 x117, U+0623 x99 (~1,260 total). The shared variant folding is therefore
load-bearing for the VLM comparison on this corpus; details in the dataset card.

---

## 2026-12-08 (later) - VLM phase started: verification findings and the code skeleton

No model has been loaded and nothing has been trained or scored. This entry
records what was verified from sources, what was decided, and what code now
exists. docs/VLM.md question numbers in brackets.

**[1] Availability and licence - VERIFIED (web, 2026-12-08).**
`Qwen/Qwen2.5-VL-3B-Instruct` is published on Hugging Face. The official repo
metadata names the licence **qwen-research (Qwen Research License)** - research
use permitted, commercial use not, which fits this thesis. Apache-2.0 labels
seen for this model elsewhere belong to mirrors and third-party catalogues, not
the official 3B repo (the 7B variant is Apache; the 3B is not). Sources: the
model card and LICENSE file at huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct and
its discussion #12.

**[2] Urdu suitability - NOT verified yet.** Must be seen, not assumed: the
notebook's first model cell generates on 5 validation images for visual
inspection before anything else runs. (Related published signal, not a
substitute: Yaqoob, Azfar & Khan 2026 benchmark VLMs zero-shot on Urdu
handwriting; printed UTRSet-Real behaviour is this project's own question.)

**[3] Transformers version - partially verified.** The model class
`qwen2_5_vl` is documented in the transformers docs from the v4.50 line onward;
the exact minimum was not pinned down from sources. Decision: the notebook
installs the current stack and PRINTS every version, and those printed versions
are recorded in this log on the first run as the de facto pins. The symptom of
a too-old build is `KeyError: 'qwen2_5_vl'`, noted in the notebook.

**[4] Memory - not measured yet, by design measured before committed.** The
notebook runs a 50-step QLoRA short run (200 images) and reports peak MB before
the full run is allowed. Secondary evidence that the budget is plausible: a
Roboflow tutorial fine-tunes Qwen2.5-VL on a free Colab T4.

**[5] PEFT/LoRA - supported.** Community QLoRA fine-tunes of this model class
exist (Roboflow tutorial; 2U1/Qwen-VL-Series-Finetune). Decision recorded: LoRA
attaches to the LANGUAGE model only (q/k/v/o + gate/up/down projections) and
the vision tower stays frozen; `src/vlm/finetune.py` resolves the concrete
module names at runtime so a transformers rename cannot silently change what
trains. r=16, alpha=32, dropout=0.05, lr 1e-4, effective batch 8 (1 x 8
accumulation), 1 epoch, seed 42, fp16 + nf4 double-quant (T4 has no bf16),
gradient checkpointing on.

**[6] Smaller fallback if the budget fails:** Qwen2-VL-2B-Instruct, only if the
measured numbers force it; switching would be recorded here as a decision.

**Experimental-protocol decisions (fairness, all in configs/vlm_printed.yaml):**

- One fixed prompt, verbatim: "Read the Urdu text in this image and output
  exactly that text, with nothing added."
- Greedy generation (do_sample false, max_new_tokens 256) - the counterpart of
  greedy CTC. No beams, sampling, reranking or retrieval.
- Images: the SAME manifests the CRNN used, resized to height 64 aspect-kept
  (the CRNN's input convention); the Qwen processor then does its own
  patching, which is part of the model. min/max_pixels 3136/262144 - the cap
  cannot be hit by a height-64 line and exists as a safety net.
- Output cleaning is ONE documented rule (src/vlm/generate.py clean_output):
  strip, unwrap one matching quote pair, collapse whitespace runs. No
  content-based prefix stripping - chat instead of transcription scores as the
  error it is. Raw generation is kept beside the cleaned one in every
  predictions file.
- Scoring: src/evaluation/metrics.evaluate, one call, same as the CRNN;
  --label zero_shot / fine_tuned is enforced against --adapter so prompt-only
  inference cannot be filed as fine-tuned.
- Test runs once per label, at the end, after all selection on validation.

**Code written (compiles; transformers-free parts smoke-tested locally):**
`src/vlm/data.py` (manifest records, height-64 image convention, chat
messages), `src/vlm/generate.py` (lazy-import loading, greedy generation,
cleaning rule), `src/vlm/evaluate.py` (split evaluation + shared metrics +
latency at batch 1 + peak memory), `src/vlm/finetune.py` (QLoRA loop, adapter
to Drive every 200 steps, test split never opened), `configs/vlm_printed.yaml`,
`notebooks/03_colab_vlm_printed.ipynb` (verify -> zero-shot smoke -> zero-shot
val -> QLoRA short -> QLoRA full -> val -> test once). Local checks: all five
modules py_compile clean; manifest reading, image resize to 64, and 8
clean_output cases pass on this machine; the heavy stack is deliberately not
installed locally (rule 5 - nothing VLM runs on the local 2 GB GPU).

---

## 2026-12-08 (later still) - Colab free quota exhausted; VLM runs move to Kaggle

**Event:** the user reported Colab's free GPU quota ran out before any VLM cell
was executed, and asked to train locally instead.

**Decision: local training refused; Kaggle Notebooks becomes the platform.**
Local training is impossible, not merely slow (rule 5): the Quadro M620 has
2 GB VRAM against the >=6-8 GB a 4-bit 3B QLoRA run needs, and CPU training of
a 3B model on a 4-core mobile i5 is out of the question. Kaggle free tier
serves the **same Tesla T4 device class** as Colab (T4 x2, ~30 GPU-hours/week,
phone-verified account required for internet + GPU), so the protocol's
T4-comparability requirement for latency and peak memory is preserved. The
Colab notebook stays valid for when that quota resets (free-tier limits
typically recover within roughly a day, not guaranteed).

**Changes made (no run, no numbers - all previous results unchanged):**

- `notebooks/04_kaggle_vlm_printed.ipynb` written (31 cells), same protocol as
  03 with the platform differences: no Drive mount - repo + data go to
  `/kaggle/tmp` (ephemeral), all results to `/kaggle/working` (the only
  downloadable folder); UTRSet-Real re-downloaded each session via gdown and
  MD5-checked (no Drive cache); an explicit cell deletes the short-run adapter;
  the full fine-tune cell advises Save Version > Save & Run All, because a dead
  interactive Kaggle session loses `/kaggle/working`.
- `REPO_URL` filled in (both notebooks 03 and 04):
  `https://github.com/AlqamaShuja/urdu-ocr-ml-ai-project.git` - verified
  publicly clonable and up to date with local main (`5586d81`) today.
- `src/vlm/generate.py`: 4-bit quantisation is now built only when
  `device == "cuda"` (bitsandbytes is CUDA-only), and CPU loads use float32
  instead of fp16 (CPU fp16 kernels are missing/slow). Before this,
  `--device cpu` - which `src/vlm/evaluate.py` already offered - would have
  crashed. The CPU path is for pipeline smokes only (~15 GB RAM, float32);
  its latency is never a reported number, and fine-tuning remains GPU-only.
- Docs updated same session (rule 0): `docs/VLM.md` (platform section, files
  table), `CLAUDE.md` (status, environment, layout).

**Local checks:** both notebooks parse as JSON (31 and 29 cells);
`src/vlm/generate.py` py_compile clean; 67/67 evaluation tests still passing.

---

## 2026-12-09 - transformers v5 compatibility fixes, before any model load

**Observed on the user's first Colab install** (free GPU quota had recovered
overnight; the 2026-12-08 exhaustion resolved itself): the `-U` install brought
**transformers 5.27.0**, accelerate 1.16.0, peft 0.22.0, bitsandbytes 0.50.2,
jiwer 3.1.0 (pinned). Two breakages surfaced in the install cell itself, both
fixed before any model was loaded:

1. **`jiwer` exposes no `__version__` attribute** - the version-print loop in
   the install cell of notebooks 03 and 04 crashed (AttributeError). Both
   notebooks now read every version from `importlib.metadata.version(...)`,
   which works regardless of module attributes.
2. **transformers v5 renamed `from_pretrained(torch_dtype=...)` to `dtype=`**
   (rename shipped in 4.56, old name dropped/unreliable in v5). `src/vlm/
   generate.py` and `src/vlm/finetune.py` now pass `dtype=`; both notebooks
   install `-U` transformers, so the installed version is always >= 4.56 and
   the new name is safe.

Also observed, judged harmless, and noted in both notebooks' install cell text:
pip warns that preinstalled `datasets 5.0.1` wants `huggingface-hub <2.0` while
2.6.0 is installed - this project never imports `datasets`.

No run, no numbers: nothing model-side has executed yet.

---

## 2026-12-09 (later) - VLM QLoRA full fine-tune TRAINED on Colab

**Colab's free GPU quota recovered overnight**, so the runs happened on Colab
(notebook 03) after all; the Kaggle notebook stays an unused, valid fallback.

**Source of every number here: the training cell's output, pasted by the user
on 2026-12-09.** Nothing below was independently re-measured.

- LoRA modules wrapped: **252 (language side only)**; trainable parameters
  **29,933,568** (printed as 1.45% of 2,063,958,016 - CAUTION: that denominator
  is an artifact of 4-bit packed weights counting as fewer elements, NOT the
  model's true total; take the total parameter count from the model card
  before it enters any thesis table).
- Train records 8,069; effective batch 8 (batch 1 x 8 accumulation);
  **1,008 optimizer steps = 1 epoch**; warmup then cosine decay from
  lr 1.00e-04 down to ~1.7e-08.
- Logged (10-step) loss: 1.6294 at step 10, falling to ~0.76-0.98 over the
  last 150 steps. Direction clearly down, no non-finite-loss abort, no OOM.
- **164.4 min total; peak GPU memory 4,467 MB** (CRNN training, same device
  class: 29.8 min, peak 2,827 MB).
- Adapter saved at steps 200/400/600/800/1000 and at the end, to
  `MyDrive/urdu_ocr/outputs/vlm_adapters/vlm_printed` on Drive.
- Warnings observed, judged harmless: `gradient_checkpointing_enable`
  deprecation (gone in transformers v6), `torch.cuda.amp.GradScaler`
  deprecation, processor `min_pixels`/`max_pixels` call deprecation (removal
  planned v5.23), bitsandbytes "inner dimension (3420) is not aligned ...
  falling back to slower implementation" (costs some step time, nothing else),
  unauthenticated HF Hub rate-limit notice.
- A fine-tuned **validation** evaluation was loading weights when the user
  pasted; its numbers are not in yet.

**Still needed from the notebook before results can be recorded** (requested
from the user the same day):

1. GPU check cell output - the device name. Expected Tesla T4; every number
   above is unanchored until confirmed.
2. Clone cell output - the `commit ...` line (which repo state trained).
3. Install cell versions as printed. Seen earlier on 2026-12-09:
   transformers 5.27.0, accelerate 1.16.0, peft 0.22.0, bitsandbytes 0.50.2;
   jiwer pinned 3.1.0.
4. Section 5b output - manifest counts (expect 8,069/986/2,096) and
   "67 passed".
5. Zero-shot smoke (5 images) output, including the **resolved model
   revision** line.
6. **Zero-shot validation evaluation full summary** - a required results row.
   If it was skipped before training, it must still be run: zero-shot scores
   are unaffected by the adapter's existence, so running it after training is
   methodologically fine.
7. QLoRA short-run (50 steps) output, if it was run.
8. **Fine-tuned validation evaluation full summary** when it finishes.

Test stays untouched until both validation rows are recorded and nothing more
will be tuned - then once per label, as always.

---

## 2026-12-09 (later II) - VLM ZERO-SHOT baseline on VALIDATION (Colab)

**Source: the full evaluation output, pasted by the user on 2026-12-09.**
`src/vlm/evaluate.py --split val --label zero_shot`, scored by the shared
`src/evaluation/` code. Model Qwen/Qwen2.5-VL-3B-Instruct, 4-bit nf4, greedy,
prompt verbatim: "Read the Urdu text in this image and output exactly that
text, with nothing added." max_new_tokens 256.

**Zero-shot, validation, n=986 - NOT a test result:**

| Metric | Value |
| --- | --- |
| CER (normalized, primary) | **0.6251** |
| CER (raw) | 0.6306 |
| WER (normalized) | **0.9673** |
| WER (raw) | 0.9703 |
| chars S/D/I/H (ref_len 57,367) | 16,039 / 7,279 / 12,544 / 34,049 |
| words S/D/I/H (ref_len 12,248) | 8,347 / 1,415 / 2,086 / 2,486 |
| exact matches | 3/986 |
| latency, batch 1 | mean 3,350.5 ms, median 2,897.4 ms ("cuda") |
| peak GPU memory (inference) | 2,376 MB |

Context, same metric code: CRNN val CER was 0.0915. Zero-shot is ~7x worse on
CER and near-total on WER - the expected starting point, recorded as-is (no
assumed winner; the fine-tuned row will say what adaptation adds).

**Qualitative findings from the worst-five print:**

- **Degenerate repetition loops dominate the worst cases**: greedy decoding
  gets stuck repeating one word until max_new_tokens (e.g. "گردش" x61,
  "کر" x~110). This inflates insertions (I=12,544 = 21.9% of ref_len) and is
  why max_new_tokens=256 acts as the only brake. Decision for now: keep greedy
  as the CTC counterpart and simply report it; revisit only if the fine-tuned
  model shows the same failure (changing generation would be selection, done
  on validation, applied to both labels).
- Worst sample is a single numeral (ref "۹", CER 19.0) - a live illustration
  of why per-sample CER can exceed 1.0 and why `1-CER` is never "accuracy".
- The model does produce Urdu script throughout - docs/VLM.md verification
  question 2 (Urdu suitability) is answered: yes, but unusable without
  adaptation.

**Reproducibility gaps in this run, both noted and addressed:**

1. `resolved revision: main` - transformers v5 no longer exposes
   `config._commit_hash` the way the code expected, so the revision did NOT
   pin to a sha. Weights were downloaded fresh on 2026-12-09.
   `src/vlm/generate.py` now asks the Hub for the concrete sha
   (huggingface_hub.model_info); applies to future runs - the user must
   re-run the notebook's clone cell before the test evaluations.
2. GPU name still not confirmed from the session's check cell (expected
   Tesla T4); latency/memory rows stay provisional until it is.

Outputs on Drive: `outputs/predictions/vlm_printed_zero_shot_val.csv`,
`outputs/metrics/vlm_printed_zero_shot_val.json`.

Fine-tuned validation evaluation was loading weights at paste time - pending.

---

## 2026-12-09 (later III) - run artifacts downloaded to the PC and verified

The user downloaded the Drive artifacts; everything below was verified locally
on the PC (all under gitignored `outputs/`). Colab hit its usage limit again
after the zero-shot run, with the fine-tuned validation evaluation unfinished.

**Adapter `outputs/vlm_adapters/vlm_printed/` - intact and as designed:**

- `adapter_model.safetensors` 119,809,088 bytes; header enumerated: **504
  tensors = 252 lora_A + 252 lora_B**, and **0 tensors on the vision tower**
  (`visual` appears in no name; targets span
  `language_model.layers.0-35` x q/k/v/o/gate/up/down). 119.8 MB is
  29,933,568 params x 4 bytes - the adapter is stored fp32. This confirms the
  training print "252 modules (language side only)".
- `adapter_config.json`: LORA, base `Qwen/Qwen2.5-VL-3B-Instruct`, r 16,
  alpha 32, dropout 0.05, task CAUSAL_LM. Its `target_modules` lists 112
  entries - PEFT's deduplicated storage form; the safetensors weights above
  are authoritative.
- `run_record.json`: the full training config is embedded (seed 42, 1 epoch,
  batch 1 x 8 accumulation, no limit/max_steps, prompt verbatim, 4-bit nf4),
  final `optimizer_step` 1008.
- `train_log.csv`: 100 rows, every 10 steps from 10 to 1000; loss
  1.629389 -> 0.755317; elapsed 101.1 s -> 9,771.5 s; peak 4,394 -> 4,467 MB.
  Matches the pasted training output line for line.

**Zero-shot validation artifacts - match the recorded numbers:**

- `outputs/metrics/vlm_printed_zero_shot_val.json` agrees field-by-field with
  the 2026-12-09 (later II) entry (cer 0.625133, wer 0.967342, raw
  0.630589/0.970281, all S/D/I/H counts, exact 3, latency 3,350.5/2,897.4 ms,
  peak 2,376 MB, n_empty_references 0, resolved_revision "main").
- `outputs/predictions/vlm_printed_zero_shot_val.csv` parses to **exactly 986
  records with 986 unique image_ids**. Its raw line count is higher (990 data
  lines) because four `raw_generation` fields legitimately contain newlines -
  the documented cleaning rule's audit trail, working as intended.

**CRNN safety copy:** `crnn_printed_best.pt` (105,478,211 bytes) now also
sits in local `outputs/checkpoints/`; the Drive copy remains the original.

Still pending, GPU-side: fine-tuned validation summary, GPU-name confirmation
from a session check cell, then test once per label with re-cloned code (so
the revision pins to a sha).

---

## 2026-12-09 (later IV) - correction: four adapter metadata files were briefly committed

The previous entry said all downloaded artifacts sit under gitignored
`outputs/` - not quite true at the time of writing. `.gitignore` predated the
new `outputs/vlm_adapters/` folder, so commit `1d057b1` carried
`adapter_config.json`, `run_record.json`, `train_log.csv` and the PEFT
`README.md` to the public repo. **The adapter weights were never committed**
(the `*.safetensors` rule caught them), so no UTRSet-Real-derived weights were
redistributed; the four files are configs/logs with no licensed content.
Fixed in the next commit: `outputs/vlm_adapters/*` ignored, the four files
untracked (they stay on disk).

---

## 2026-12-10 - fine-tuned validation re-run in progress; model revision PINNED

- Yesterday's fine-tuned validation run died with Colab's usage limit before
  writing anything: the user confirmed neither
  `vlm_printed_fine_tuned_val.json` nor `...csv` exists on Drive. Nothing was
  lost but time; the evaluation re-started 2026-12-10 in a fresh session.
- **Model revision pinned** (user-pasted output, re-cloned code with the Hub
  lookup fix): Qwen/Qwen2.5-VL-3B-Instruct resolved to commit
  **`66285546d2b821cf421d4f5eb2576359d3770cd3`**. This sha is the citable
  revision for the VLM runs. The zero-shot val row (2026-12-09) ran weights
  downloaded fresh that day from the same model id, recorded then only as
  "main" - functionally the same snapshot window, stated as such.
- In-progress observation at 325/986: per-image generation times are often
  6-8 s, higher than the zero-shot mean of 3.35 s. No interpretation until
  the final summary (an unmerged LoRA adapter does add per-token compute).
- `outputs/figures/vlm_printed_train_loss.png` generated locally from the
  verified `train_log.csv` (loss 1.6294 -> 0.7553 over steps 10-1000, with
  the warmup + cosine lr on a second axis), for the user's presentation.
- Standing note for the presentation and thesis alike: **no placeholder or
  "dummy" values are recorded anywhere** - every number in this log comes
  from a measured run, and the fine-tuned validation row stays empty until
  its summary lands. "Test pending by design" is the correct, defensible
  status for the final evaluations.
- Still missing from the session outputs: the GPU-check cell's device line
  (expected Tesla T4).

---

## 2026-12-10 (later) - VLM FINE-TUNED validation scored

**Source:** `vlm_printed_fine_tuned_val.json`, written by the completed run on
Drive, downloaded by the user and verified locally in `outputs/metrics/`
(the cell's printed summary was cut off in the user's copy; the JSON is the
authoritative record and carries every field). Adapter
`vlm_printed` (1,008-step QLoRA), model revision pinned
`66285546d2b821cf421d4f5eb2576359d3770cd3`, same prompt and greedy generation
as the zero-shot row, scored by the shared `src/evaluation/` code.

**Fine-tuned, validation, n=986 - NOT a test result:**

| Metric | Fine-tuned | (Zero-shot, same split) |
| --- | --- | --- |
| CER (normalized, primary) | **0.2790** | 0.6251 |
| CER (raw) | 0.2791 | 0.6306 |
| WER (normalized) | **0.6253** | 0.9673 |
| WER (raw) | 0.6255 | 0.9703 |
| chars S/D/I/H (ref 57,367) | 8,684 / 4,169 / 3,152 / 44,514 | 16,039 / 7,279 / 12,544 / 34,049 |
| words S/D/I/H (ref 12,248) | 6,044 / 675 / 940 / 5,529 | 8,347 / 1,415 / 2,086 / 2,486 |
| exact matches | 21/986 | 3/986 |
| latency, batch 1 | mean 6,359.3 ms, median 6,557.5 ms | mean 3,350.5 ms, median 2,897.4 ms |
| peak GPU memory (inference) | 2,490 MB | 2,376 MB |

**Readings:**

- Fine-tuning cut CER from 0.6251 to 0.2790 (2.2x) and WER from 0.9673 to
  0.6253 on validation. Still well above the CRNN (val CER 0.0915) - recorded
  as measured, no assumed winner.
- **The repetition-loop failure mode largely disappeared**: character
  insertions fell 12,544 -> 3,152 and hits rose 34,049 -> 44,514. Total
  emitted characters now roughly match reference length.
- Normalized and raw CER are now nearly identical (0.2790 vs 0.2791): the
  fine-tuned model emits the dataset's own letter variants, so normalization
  barely moves the score.
- **Latency roughly doubled vs zero-shot** (median 2,897 -> 6,558 ms) despite
  similar output lengths. Working hypothesis: the unmerged LoRA adapter's
  per-token overhead on the 4-bit base; also the two runs were different
  sessions and the GPU name is STILL unconfirmed for both (expected T4).
  For the thesis: state latency as measured with the adapter unmerged;
  merging (merge_and_unload) would likely lower it but was not measured.
- Caution against over-reading WER 0.6253: word-level S=6,044 says most words
  still contain at least one character error even when the line is close.

Pending: the fine-tuned predictions CSV (for error analysis; still on Drive),
the GPU-check device line, and then test - once per label - when the user
confirms nothing more will be tuned.

---

## 2026-12-10 (later II) - GPU confirmed Tesla T4; fine-tuned predictions CSV verified

- **GPU-check output provided by the user** from the Colab session used for
  the VLM evaluations: `device: Tesla T4`, `total VRAM: 15.6 GB`,
  `torch 2.14.1+cu130`, CUDA available. The latency/memory columns of the
  fine-tuned validation row are now anchored to the T4 device class, as the
  protocol requires. (The zero-shot val session's check-cell output was never
  captured; same platform and free tier, stated as such in the thesis.)
- `vlm_printed_fine_tuned_val.csv` downloaded from Drive and verified locally
  in `outputs/predictions/`: **exactly 986 records, 986 unique image_ids,
  0 empty predictions** - consistent with the collapsed-repetition reading.
- The remaining GPU work is test only, once per label. Session budget note:
  at measured val paces, zero-shot test (2,096 lines x ~3.4 s) is ~2 h and
  fine-tuned test (x ~6.4 s) is ~3.5-4 h; if one free session cannot hold
  both, each test cell stands alone and the unfinished one simply runs in the
  next session - a death between the two cells loses nothing.

---

## 2026-12-10 (later III) - semester submission documents rewritten to the printed-only scope

Open issue 1 (documents described the old four-group scope) is closed, except
for the still-blank supervisor name. Both documents were regenerated from
their build scripts (`reports/semester_submission/build/`), never edited as
.docx, and visually verified page by page via Word-exported PDF renders:
**Project_Report.docx, 24 pages / 8,598 words; Literature_Review.docx,
17 pages / 6,207 words**, both dated December 2026.

**Project Report changes:** title and problem statement printed-only, with
the 2026-12-08 scope change disclosed in 1.3/1.6 and the handwritten removal
stated explicitly (no handwritten figure appears in any results content);
research questions renumbered to four; Table 2 now the two groups (2a/2b) with
current status; dataset section single-corpus, with the normalization evidence
replaced by the 2026-12-08 UTRSet-Real measurements (NFKC changes 101 labels,
no presentation forms, variant counts 498/318/117/99, ؤ kept); the plateau
diagnosis compressed to prose as a pilot-phase finding with a pointer to this
log; NEW section 4.6 reporting the VLM phase from this log's entries -
verification (Qwen Research License, pinned revision 6628554...), zero-shot
val CER 0.6251 / WER 0.9673 with the repetition failure mode, the QLoRA
fine-tune (252 language-side modules, 29,933,568 params, 1,008 steps,
164.4 min, peak 4,467 MB, Figure 3 = the loss curve from train_log.csv), and
fine-tuned val CER 0.2790 / WER 0.6253 with the unmerged-adapter latency
caveat; Section 5 rebuilt around the validation three-way table and the
pending test table; conclusion and limitations rewritten accordingly. Tables
renumbered 1-10.

**Literature Review changes:** title printed-only; handwriting kept as field
context but no longer claimed as a project domain; research gap 2 (cross-
domain comparison) explicitly left open by the scope change; December 2026.

Every number in both documents traces to this log or the dataset card; the
VLM test cells remain marked pending - nothing unmeasured is stated as a
result. Build note: pymupdf was installed into the local venv for the page
render check only (dev tool, not added to requirements.txt).

---

## 2026-12-10 - poster assets generated locally (no new measurements)

For the course poster/viva, `outputs/figures/poster/` (gitignored) now holds:
`crnn_training_curve.png` and `val_cer_comparison.png` (both drawn only from
numbers already recorded here: the notebook train log CSV and
`vlm_printed_zero_shot_val.json`), and `poster_examples.html` (validation-split
line images with ground truth, VLM zero-shot predictions from the recorded
predictions CSV, and CRNN predictions produced on CPU via the demo path on a
handful of validation images - illustration only, not evaluation; test data
untouched). Generated by a scratchpad script, not committed. No result in any
table changes because of this entry.
