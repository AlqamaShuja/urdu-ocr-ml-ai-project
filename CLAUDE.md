# CLAUDE.md - project brief for AI coding agents

You are working on a Master's thesis project. Read this file fully before acting.
It is the entry point; the two detail files are:

- **[docs/CRNN.md](docs/CRNN.md)** - Model A, the CRNN baseline. Built, trained, done.
- **[docs/VLM.md](docs/VLM.md)** - Model B, the vision-language model. In progress.

---

## RULE 0 - KEEP THESE FILES CURRENT

**Whenever you change the project, update the matching file in the same session,
before you finish your turn.** This is not optional and not a nicety: these files
are the only memory across sessions. A change that is not written down here did
not happen as far as the next session is concerned.

| What you changed | Update |
| --- | --- |
| CRNN code, config, results | `docs/CRNN.md` |
| VLM code, model choice, results | `docs/VLM.md` |
| Project status, rules, environment, open issues | this file |
| Any decision, run, or finding, with its evidence | `reports/experiment_log.md` (append-only) |
| Dataset facts, counts, licences, exclusions | `reports/dataset_card.md` |

`reports/experiment_log.md` is **append-only**. Never edit a past entry; add a new
one that corrects it. Date every entry.

Do not write results you have not measured. Do not write "complete" for something
you have not run.

---

## The project

**Title:** Comparative Evaluation of CRNN and Fine-Tuned Vision-Language Models
for Printed Urdu Text Recognition.
Master's in ML/AI, NUST (PNEC).

**Question:** how do a CRNN+CTC baseline and a parameter-efficiently fine-tuned
small VLM compare on printed Urdu text recognition, under one identical
evaluation protocol?

**SCOPE CHANGE 2026-12-08: the handwritten domain was removed**, at the user's
direction, after its CRNN baseline was already finished. Everything handwritten
(NUST-UHWR manifests, config, notebook, audit) was deleted in one commit and is
recoverable from git history (the state before removal is commit `feb170e`).
The handwritten results (test CER 0.1068, WER 0.3829) stay recorded in
`reports/experiment_log.md` but are **not part of the study** and must not
appear in any results table. Consequences are listed in the 2026-12-08 log
entry - including that the already-written semester submissions in
`reports/semester_submission/` still describe the old four-group scope.

**Two experiment groups.** No assumed winner.

| # | Model | Data | Granularity | Status |
| --- | --- | --- | --- | --- |
| 1 | CRNN + CTC | **UTRSet-Real** | line | **DONE - test CER 0.1002, WER 0.3908** |
| 2 | VLM (zero-shot, then LoRA fine-tuned) | **UTRSet-Real** | line | **val scored: zero-shot CER 0.6251, fine-tuned CER 0.2790; test pending** |

Zero-shot and fine-tuned VLM results are two separate rows, labelled as such.

**The user is a beginner in practical ML with limited time.** Explain steps in
simple Roman Urdu; write code, comments, filenames and documentation in English.
Work in small verifiable steps, not one large dump. After each step say what files
should exist, what to run, what output to expect, and how to troubleshoot.

---

## Hard rules - do not violate

1. **Never train, tune, or select on test data.** `src/crnn/train.py` does not open
   the test manifest at all. Keep it that way for the VLM too: prompt selection,
   if any, happens on validation. Evaluate on test once, when selection is final.
   The CRNN's test evaluation has already happened - do not run it again.
2. **Both models must be scored by `src/evaluation/`** - the same normalizer and
   the same metric code. If one side is scored differently, the experiment measures
   the scoring, not the models.
3. **Never call prompt-only inference "fine-tuning."** Label zero-shot and
   fine-tuned results separately and explicitly.
4. **Never reverse an Urdu string** because the script is right-to-left. Text is
   stored in logical order. Display direction is the renderer's job.
5. **Never claim the local 2 GB Quadro M620 can fine-tune a VLM.** It cannot.
6. **Do not invent** dataset sizes, licences, citations, model capabilities or
   results. Verify from the official source or from an actual run, and record where
   the number came from.
7. **Do not add a web frontend or backend.** This is a research project.
8. **Ask before large downloads, paid cloud usage, or anything hard to reverse.**
   (Standing exception given 2026-12-08: downloads needed for the VLM work are
   pre-approved by the user.)
9. **No external language model on one side only.** The CRNN uses greedy CTC
   decoding with no language model, because the VLM already contains one. Adding a
   beam-search LM to the CRNN alone would measure language modelling, not reading.

---

## Current status (last updated 2026-12-09)

| Step | Status |
| --- | --- |
| Environment setup and verification | **complete** |
| Shared normalization + CER/WER code | **complete**, 67 tests passing |
| UTRSet-Real downloaded, audited, manifests + vocabulary built | **complete** |
| CRNN printed baseline | **DONE - test CER 0.1002, WER 0.3908** (details in docs/CRNN.md) |
| Handwritten domain | **removed from scope 2026-12-08**; in git history only |
| Semester submissions (Project Report + Literature Review .docx) | **rewritten 2026-12-10 to the printed-only scope** with the VLM validation results (test rows marked pending); supervisor name still blank |
| VLM code skeleton (src/vlm/, config, notebook) | **written 2026-12-08, nothing run yet** |
| VLM zero-shot baseline | **VAL scored 2026-12-09: CER 0.6251, WER 0.9673** (986 lines, Colab; test pending) |
| VLM QLoRA fine-tune | **TRAINED 2026-12-09** (Colab, 1,008 steps, 164.4 min, peak 4,467 MB); **VAL scored 2026-12-10: CER 0.2790, WER 0.6253** (test pending) |

The CRNN printed checkpoint `crnn_printed_best.pt` (epoch 23, val CER 0.0915)
lives on the user's Google Drive at `MyDrive/urdu_ocr/outputs/checkpoints/`, not
in this repository. Verified local backups (2026-12-09, gitignored) also exist:
the checkpoint in `outputs/checkpoints/`, the VLM LoRA adapter in
`outputs/vlm_adapters/vlm_printed/`, and the zero-shot val predictions/metrics. Training: Colab T4, 30 epochs, 29.8 min, peak 2,827 MB;
inference 12.7 ms/image at batch 1 on the T4.

Every other checkpoint in `outputs/checkpoints/` is a diagnostic
(`smoke_local_*`, `local_demo_*`, `bucket_check_*`, `diag*`) and **must never
appear in a results table**. Most also predate the image-flip and GroupNorm
changes and will not load.

**A demo web app exists, outside this repository**, at
`E:\alqama_nust\urdu-ocr-demo` (FastAPI + React). The user asked for it
explicitly; rule 7 still holds for *this* repository. It imports `src/crnn` and
`src/data` instead of copying any preprocessing - if you change anything under
`src/crnn/dataset.py` or `train.dataset_kwargs()`, that app is what can silently
break. It still serves the (now out-of-scope) handwritten checkpoint, which is
why the `NUST_UHWR_PIXEL_*` fallback constants in `src/crnn/dataset.py` must
stay. It produces no research numbers.

**Next: test, once per label - nothing else remains before it.** Both
validation rows are recorded (zero-shot CER 0.6251, fine-tuned CER 0.2790).
Before or with the test session, still collect: the GPU-check device line
(expected Tesla T4 - neither eval session's GPU name is confirmed yet) and the
fine-tuned predictions CSV from Drive (error analysis). Test runs only after
the user confirms nothing more will be tuned; the model revision to expect is
`66285546d2b821cf421d4f5eb2576359d3770cd3`.

---

## Open issues

1. **Supervisor name is blank** in both semester documents' title blocks
   (`reports/semester_submission/`). The documents themselves were rewritten to
   the printed-only scope on 2026-12-10 (two experiment groups, UTRSet-Real
   normalization evidence, VLM validation results included, VLM test rows
   explicitly pending, scope change disclosed). They are generated: edit the
   scripts in `reports/semester_submission/build/` and rebuild; never edit the
   .docx by hand.
2. **Printed-domain licence obligations.** UTRSet-Real is **CC BY-NC-SA 4.0,
   academic and research use only**: cite the UTRNet paper, non-commercial use
   only, and any redistributed derivative - including trained weights - carries
   the same licence. Same for any VLM LoRA adapter trained on it.
   `data/manifests/DATA_LICENCES.md` has the details. The user has stated
   (2026-12-08) that results will only be run and shown, not published or
   redistributed, which is within the licence.
3. **Full-page images are out of scope.** Both models read one text line. Page
   support needs line segmentation, which is a separate stage and deliberately
   not part of the comparison. `scripts/predict_image.py` warns on page-like
   input.

Issues closed by the 2026-12-08 scope change (they concerned only NUST-UHWR):
the handwritten GPU latency re-measurement, the two suspect handwritten test
labels (`02786.jpg`, `02792.jpg`), and the handwritten notebook's wrong
checkpoint-path claim. The records remain in the log and in git history.

---

## Environment

Windows 11, Python **3.12.10**, local venv at `.venv`. Beware: Python 3.15 is also
installed and is the `py` launcher default - always use the venv's `python`.

```bat
cd E:\alqama_nust\urdu_ocr_project
.venv\Scripts\activate.bat
```

(The user often uses **cmd**, where `Activate.ps1` silently does nothing. In
PowerShell use `.\.venv\Scripts\Activate.ps1`.)

Local PyTorch is **CPU-only on purpose** (`torch==2.15.0+cpu`). `CUDA available:
False` locally is correct. Package versions are pinned in `requirements.txt` to
mature lines (numpy 2.2, pandas 2.3, opencv 4.14, jiwer 3.1) because an unpinned
install pulled in pandas 3.x and opencv 5.x, whose APIs differ from published
tutorials.

Hardware: i5-7440HQ (4 cores, mobile), 24 GB RAM, Quadro M620 **2 GB** (unusable
for training). **All real training runs on a free cloud T4.** Both the CRNN and
the VLM fine-tune ran on Google Colab free tier. Colab's free quota ran out on
2026-12-08 and recovered overnight; **Kaggle Notebooks**
(`notebooks/04_kaggle_vlm_printed.ipynb`, free T4 x2, ~30 GPU-hours/week,
phone-verified account needed) is the standing fallback for cooldowns. Both
platforms serve the same Tesla T4, so latency/memory stay comparable.

### Verification commands

```bat
python scripts/check_env.py          REM expect: Result: PASSED
python scripts/test_evaluation.py    REM expect: 67 passed, 0 failed
```

Run `test_evaluation.py` after **any** change under `src/evaluation/` - that code
produces every number in the thesis.

---

## Repository layout

```text
CLAUDE.md                 this file
docs/CRNN.md              Model A detail
docs/VLM.md               Model B detail
README.md                 human-facing setup and run instructions
configs/                  YAML, one per experiment
data/
  raw/                    datasets, gitignored
  manifests/              CSV manifests + vocabulary, committed (CC BY-NC-SA 4.0)
src/
  data/                   manifest building, vocabulary
  crnn/                   model, dataset, decode, train, evaluate
  vlm/                    Model B: data, generation, finetune, evaluate
  evaluation/             normalize_text.py, metrics.py  <- shared by both models
scripts/                  env check, tests, overfit test, demo
notebooks/                00 smoke, 02 CRNN printed, 03 VLM Colab, 04 VLM Kaggle
outputs/                  checkpoints, predictions, metrics, figures (gitignored)
reports/                  dataset_card.md, experiment_log.md, licence notes
  semester_submission/    Project_Report.docx + Literature_Review.docx (OLD SCOPE)
```

---

## Where the reasoning lives

Do not re-derive these. Read them.

| File | Holds |
| --- | --- |
| `reports/dataset_card.md` | every dataset fact, with its source and date; licences; the exclusions and why; the normalization evidence |
| `reports/experiment_log.md` | append-only decision and run history, dated |
| `docs/CRNN.md` | architecture, width arithmetic, gotchas, the final printed result |
| `docs/VLM.md` | what must be verified before running, constraints, fairness rules, plan |

### Decisions already made - do not silently reopen

- **Printed-only scope** (2026-12-08, user decision). The study is CRNN vs VLM on
  UTRSet-Real lines. Bringing handwritten back means reverting the removal commit
  and re-reading the 2026-12-08 log entry.
- **UTRSet-Real is the corpus** (2026-11-22): line-level, real scans,
  CC BY-NC-SA 4.0. The previous choice, Synthetic-R-Urdu, is unreachable and
  unlicensed.
- **Normalization: NFKC, plus folding Arabic letter variants to Urdu forms.**
  Diacritics kept. Digits NOT folded. Genuine Urdu letters (آ ؤ ئ ھ ے) NOT folded.
  Evidence in `reports/dataset_card.md` - measured on UTRSet-Real on 2026-12-08:
  no presentation forms in the ground truth, but ~1,260 Arabic-variant letters,
  and NFKC alone changes 101 raw labels.
- **Greedy CTC decoding only**, no external language model.
- **Validation split carved from train by book** (12 books, seed 42), because
  UTRSet-Real ships none; a line-level carve would be optimistic.

If the user asks to change one of these, say what it affects and update
`reports/dataset_card.md` and `reports/experiment_log.md` with the new decision.

---

## Data

**UTRSet-Real** (printed, real scans), from the UTRNet project (Rahman, Ghosh &
Arora, ICDAR 2023), **CC BY-NC-SA 4.0 - academic use only, cite the paper**.
`UTRSet-Real.zip`, 211,701,799 bytes, MD5 `38992ee7031c39bd61755ffc60aaf992`.
11,161 line images at their natural scan size (322 distinct heights), so the
loader resizes to height 64.

**Usable counts: 8,069 train / 986 val / 2,096 test = 11,151.** Ten training
records are excluded, each too narrow at height 64 for CTC; five of them are not
text lines at all. None is in test. The validation split is carved from train
**by book** (12 books, seed 42) because the dataset ships none.

Vocabulary: **151 characters, 152 CTC outputs**, train only, 0 CER floor.
Pixel statistics: mean 0.570364, std 0.195030, background 0.714 - grey book
scans, not white paper.

**Known data limitations to report in threats to validity:** real scans of old
books (degradation, bleed-through); 30 transcriptions appear in both train and
test (mostly bare numerals; reported, not removed); the generalization caveat
that reported CER is in-domain.

The handwritten corpus (NUST-UHWR) is **no longer part of the project**; its
facts live in git history and in `reports/experiment_log.md`. The raw files may
still sit in `data/raw/nust_uhwr/` on disk - they are gitignored and harmless,
and the user can delete them to free ~0.5 GB.

---

## Metrics

From `src/evaluation/metrics.py`. Both models, same code.

- **CER and WER are corpus-aggregated**, not averaged per sample.
- **Spaces count as characters** in CER.
- Every run reports **normalized (primary)** and **raw (stricter secondary)**.
- Substitutions, deletions and insertions are reported alongside the rate.
- **`1 - CER` is never reported as "accuracy"** - CER can exceed 1.0.
- Also reported: inference latency (at batch size 1, with device stated),
  parameter count, peak GPU memory, training time.

**Latency and memory must be measured on the same device class for both models.**
The CRNN printed numbers exist on a Tesla T4 (12.7 ms/image, peak 2,827 MB), so
the VLM must be measured on a T4 as well, or those columns are not comparable.
