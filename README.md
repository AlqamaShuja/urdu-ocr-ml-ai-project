# Comparative Evaluation of CRNN and Fine-Tuned Vision-Language Models for Printed Urdu Text Recognition

Master's-level Machine Learning & AI project, NUST (PNEC).

## For AI coding agents

Start with **[CLAUDE.md](CLAUDE.md)**, then **[docs/CRNN.md](docs/CRNN.md)** or
**[docs/VLM.md](docs/VLM.md)** depending on what you are working on. Those files
carry the project rules, the decisions already made and the open issues, and they
must be updated whenever the project changes.

## Research question

How do a CRNN + CTC baseline and a parameter-efficiently fine-tuned small
vision-language model (VLM) compare on **printed Urdu** text recognition, under
an identical evaluation protocol?

(The project originally also covered handwritten Urdu; that domain was removed
on 2026-12-08. Its record lives in `reports/experiment_log.md` and git history.)

Experiment groups, no assumed winner:

| # | Model | Data | Status |
| --- | --- | --- | --- |
| 1 | CRNN + CTC | UTRSet-Real (line level) | **done** - test CER 0.1002, WER 0.3908 |
| 2a | VLM, zero-shot | UTRSet-Real (line level) | not run |
| 2b | VLM, LoRA fine-tuned | UTRSet-Real (line level) | not run |

Reported metrics: CER, WER, inference latency, parameter count, peak GPU memory,
training time. Zero-shot and fine-tuned VLM results are always separate rows.

## Experiment design

Both models read the same manifests (`data/manifests/utrset_real_*.csv`) and are
scored by identical code in [src/evaluation/](src/evaluation/): same text
normalization, same corpus-aggregated CER/WER. The CRNN uses greedy CTC decoding
with no external language model; VLM generation is kept plain for the same
reason. The reasoning behind the design is in
[reports/dataset_card.md](reports/dataset_card.md).

## Where each task runs

| Task | Machine | Why |
| --- | --- | --- |
| Coding, notebooks, Git | Local Windows PC | No GPU needed |
| Dataset inspection, manifest building | Local | CPU and disk work |
| Text normalization, CER/WER evaluation | Local | Pure CPU |
| CRNN tiny overfit test | Local CPU | Minutes, proves the pipeline learns |
| CRNN training (done) | Google Colab GPU (T4) | Too slow on 4 CPU cores |
| VLM zero-shot inference | Kaggle GPU (T4) | Needs far more than 2 GB VRAM |
| VLM QLoRA fine-tuning | Kaggle GPU (T4) | Not feasible locally |
| Charts, error analysis, write-up | Local | CPU only |

The local NVIDIA Quadro M620 has **2 GB VRAM**. It is not used for training and
cannot fine-tune a VLM. The local PyTorch install is CPU-only on purpose.

## Local setup (Windows PowerShell)

Run these from the project root, `E:\alqama_nust\urdu_ocr_project`.

### 1. Verify the base tools

```powershell
python --version        # expect Python 3.12.x
python -m pip --version
git --version
```

### 2. Create and activate the virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

The prompt should now start with `(.venv)`. Confirm the right interpreter:

```powershell
python -c "import sys; print(sys.executable)"
```

### 3. Install the local packages

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Install PyTorch (CPU)

PyTorch is deliberately not in `requirements.txt`, because on Windows the CPU build
comes from a separate index:

```powershell
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

### Why the versions are pinned

Every package in `requirements.txt` is pinned to an exact version. An unpinned
install resolves to the newest release of each package, which here pulled in
pandas 3.x and opencv 5.x. Those are major-version jumps whose APIs differ from
almost all published OCR tutorials and documentation, which costs debugging time
for no research benefit. The pins stay on the mature line of each package:
numpy 2.2, pandas 2.3, opencv 4.14, pillow 11.3, matplotlib 3.10, jiwer 3.1.

Confirm nothing conflicts after any dependency change:

```powershell
python -m pip check      # expect "No broken requirements found."
```

### 5. Register the Jupyter kernel

```powershell
python -m ipykernel install --user --name urdu-ocr --display-name "Python (Urdu OCR)"
```

Always select the **Python (Urdu OCR)** kernel in notebooks, so they use this
virtual environment rather than a global Python.

### 6. Verify everything

```powershell
python scripts/check_env.py
```

Expect `Result: PASSED`. The script checks the interpreter, the core packages, a
CPU tensor op, a CTC loss forward/backward pass, and Urdu Unicode round-tripping.
`CUDA available: False` is the expected and correct outcome locally.

### 7. Lock the versions

```powershell
python scripts/freeze_env.py
```

This writes `requirements-lock.txt` with the exact resolved versions. Commit it.

## Colab setup

Open `notebooks/00_colab_gpu_smoke_test.ipynb` in Google Colab and run it at the
start of **every** session, before any training. It reports the assigned GPU, the
session's PyTorch/CUDA versions and the usable VRAM, all of which must be recorded
in `reports/experiment_log.md` because Colab assigns different hardware each time.

## Data pipeline

The dataset is **UTRSet-Real** (printed Urdu lines, real book scans), from the
UTRNet project (Rahman, Ghosh & Arora, ICDAR 2023) - **CC BY-NC-SA 4.0, academic
and research use only, cite the paper**. Download links are on the project page:
<https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition>.

Downloaded datasets are untrusted data, so each script takes the data path as an
argument and the manifest builder runs with `python -I` (isolated mode), which
stops anything inside the data directory from being imported.

```powershell
# 1. Place UTRSet-Real.zip in data\raw\utrset_real\ and verify the checksum
certutil -hashfile data\raw\utrset_real\UTRSet-Real.zip MD5
#    must print 38992ee7031c39bd61755ffc60aaf992

# 2. Extract
tar -xf data\raw\utrset_real\UTRSet-Real.zip -C data\raw\utrset_real\

# 3. Build the manifests both models read (carves validation by book, seed 42,
#    and applies the 10 documented exclusions)
python -I -m src.data.prepare_dataset --dataset utrset_real `
  --root data/raw/utrset_real/UTRSet-Real --out data/manifests

# 4. Build the CRNN vocabulary from the TRAIN split only
python -I -m src.data.vocabulary --dataset utrset_real --manifests data/manifests
```

The committed manifests in `data/manifests/` are the output of exactly these
steps; rebuilding reproduces them byte for byte.

### Verifying the evaluation code

```powershell
python scripts/test_evaluation.py     # expect "67 passed, 0 failed"
```

This covers the normalizer and the CER/WER arithmetic. Run it after any change to
[src/evaluation/](src/evaluation/), because that code produces every number in the
thesis.

### Verifying the CRNN pipeline

Before any GPU training, confirm the pipeline can learn by memorising a handful of
images (minutes on CPU):

```powershell
python scripts/overfit_test.py --samples 8 --steps 300
```

Expect `PASSED`, with CER reaching 0.0000 and 8/8 exact matches. A model that
memorises eight images is useless - the point is that if this fails, something in
data loading, label encoding, CTC or decoding is broken, and finding that out here
costs minutes instead of GPU hours.

CER staying at 1.0 for the first ~100 steps while the loss falls is normal: CTC
models first learn to emit blanks everywhere, then start emitting characters.

## Training and evaluation

### CRNN - already done, do not redo

The CRNN baseline is finished: trained via
[notebooks/02_colab_crnn_printed.ipynb](notebooks/02_colab_crnn_printed.ipynb) on
a Colab T4 and evaluated **once** on the held-out test split on 2026-11-28
(test CER 0.1002, WER 0.3908). The checkpoint `crnn_printed_best.pt` lives on
Google Drive (`MyDrive/urdu_ocr/outputs/checkpoints/`). Evaluating on test again,
or retraining after having seen the test number, would turn the test set into a
second validation set.

For reference, the commands the notebook wraps:

```powershell
# local smoke run of the loop (~minutes, CPU; val_CER 1.0000 here is expected)
python -m src.crnn.train --config configs/crnn_printed.yaml `
  --limit-train 300 --limit-val 100 --epochs 2 --batch-size 8 --run-name smoke_local

# final evaluation - ALREADY RUN, shown for the record
python -m src.crnn.evaluate --checkpoint outputs/checkpoints/crnn_printed_best.pt `
  --split test
```

### VLM - next

See [docs/VLM.md](docs/VLM.md) for the plan. The active runner is
`notebooks/04_kaggle_vlm_printed.ipynb` (Kaggle free T4 - Colab's free quota
ran out on 2026-12-08; `03_colab_vlm_printed.ipynb` is the equivalent Colab
runner for when it resets). Zero-shot baseline first, then QLoRA fine-tuning;
both scored by `src/evaluation/` on the same manifests as the CRNN. Both
platforms serve a Tesla T4, so latency and memory stay comparable with the
CRNN's numbers.

### Read a single image (demo)

```powershell
python scripts/predict_image.py `
  --checkpoint outputs/checkpoints/crnn_printed_best.pt --image my_line.jpg
```

**One text line per image.** The model has never seen a full page; given one it
squashes every line into 64 pixels and the output is meaningless. The script warns
when an image looks like a page. This is a demo - reported numbers come from the
evaluation scripts.

## Repository layout

```text
.
├── configs/            # YAML experiment configs (one per run)
├── data/
│   ├── raw/            # Downloaded datasets - never committed
│   ├── processed/      # Preprocessed images - never committed
│   └── manifests/      # CSV/JSON: image path, transcription, split (CC BY-NC-SA 4.0)
├── notebooks/          # 00 smoke, 02 CRNN printed, 03 VLM Colab, 04 VLM Kaggle
├── scripts/            # Environment checks and utilities
├── src/
│   ├── data/           # Manifest building, vocabulary
│   ├── crnn/           # CRNN model, dataset, training, CTC decoding, evaluation
│   ├── vlm/            # VLM data prep, generation, QLoRA fine-tuning, evaluation
│   └── evaluation/     # Shared text normalization, CER/WER
├── outputs/            # Checkpoints, predictions, metrics, figures - not committed
└── reports/            # Dataset card, experiment log, semester submissions
```

`src/evaluation/` is shared by both models on purpose: the CRNN and the VLM must be
scored by identical normalization and metric code for the comparison to be fair.

## Troubleshooting

### torch WinError 126 (`shm.dll or one of its dependencies`)

```
OSError: [WinError 126] The specified module could not be found.
Error loading "...\torch\lib\shm.dll" or one of its dependencies.
```

The PyTorch wheel is fine. The missing dependency is the **Microsoft Visual C++
2015-2022 x64 Redistributable**, which PyTorch's compiled DLLs link against and
which Windows does not always ship. Confirm it with:

```powershell
Test-Path C:\Windows\System32\vcruntime140_1.dll   # False means it is missing
```

Install it (choose one), then restart the terminal:

```powershell
winget install --id Microsoft.VCRedist.2015+.x64 -e
```

or download and run <https://aka.ms/vs/17/release/vc_redist.x64.exe>.

Re-verify:

```powershell
python scripts/check_env.py
```

### PowerShell refuses to run `Activate.ps1`

```
.venv\Scripts\Activate.ps1 cannot be loaded because running scripts is disabled
```

Either use `cmd` with `.venv\Scripts\activate.bat`, or allow local scripts for
your own user only:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Urdu text prints as `?????` in the terminal

A terminal display issue, not a data problem. `scripts/check_env.py` forces UTF-8
on stdout. If it still looks wrong, use a font with Urdu coverage, or inspect the
code points instead of the rendered glyphs. Never "fix" this by reversing or
re-encoding the stored string.

### A notebook cannot find the project packages

The notebook is on the wrong kernel. Select **Python (Urdu OCR)** via
*Kernel > Change kernel*, and confirm inside the notebook with:

```python
import sys; print(sys.executable)   # must point into .venv
```

## Non-negotiable project rules

- Official test splits are preserved. Never train, tune or select prompts on test data.
- Prompt-only inference is labelled **zero-shot**, never "fine-tuned".
- Urdu strings are stored in logical order. The Unicode string is never reversed
  just because the script renders right-to-left.
- Dataset sizes, licences, splits and results are taken from the official source or
  from an actual run. Nothing is estimated or invented.
- No web frontend or backend. This is an experimental research project.
- UTRSet-Real is CC BY-NC-SA 4.0: academic use only, cite the UTRNet paper, and
  anything trained on it carries the same licence if redistributed.
