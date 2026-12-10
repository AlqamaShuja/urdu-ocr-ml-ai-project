# Model B - fine-tuned vision-language model (printed Urdu, UTRSet-Real)

Read [../CLAUDE.md](../CLAUDE.md) first. **Rule 0 applies: update this file whenever
you change VLM code, the model choice, or results.**

Since 2026-12-08 the project is **printed-only** (the handwritten domain was
removed; see `reports/experiment_log.md`). The VLM is compared against the
finished CRNN printed baseline: test CER 0.1002, WER 0.3908
([CRNN.md](CRNN.md)).

---

## Status

**QLoRA fine-tune: TRAINED 2026-12-09, on Colab** (the free quota recovered
overnight; the Kaggle fallback notebook was not needed). From the training
cell's output, pasted by the user: 1,008 optimizer steps (1 epoch over 8,069
train lines, effective batch 8) in **164.4 min**, peak GPU memory **4,467 MB**,
LoRA on 252 language-side modules, **29,933,568 trainable parameters**, logged
loss falling from 1.63 to ~0.8-0.9. Adapter on Drive at
`MyDrive/urdu_ocr/outputs/vlm_adapters/vlm_printed`, saved every 200 steps.

**Zero-shot validation: scored 2026-12-09** (table below). **Artifacts verified
locally the same day:** the adapter holds 504 LoRA tensors = 252 modules, all
language-side, zero on the vision tower (fp32, 119.8 MB = 29.93M params x 4);
`train_log.csv` is complete (100 rows, loss 1.63 -> 0.76); the zero-shot val
metrics JSON and predictions CSV (exactly 986 records) match the log. Still
pending: the fine-tuned validation summary, the GPU name from the session's
check cell, the smoke/short-run outputs for the log - and test, once per
label, at the very end.

## Results so far - VALIDATION only (test untouched)

| Row | Split | CER | CER raw | WER | WER raw | Exact | Latency (batch 1) | Peak GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VLM zero-shot | val (986) | **0.6251** | 0.6306 | 0.9673 | 0.9703 | 3/986 | mean 3,350.5 ms, median 2,897.4 ms | 2,376 MB |
| VLM fine-tuned (QLoRA) | val (986) | **0.2790** | 0.2791 | 0.6253 | 0.6255 | 21/986 | mean 6,359.3 ms, median 6,557.5 ms | 2,490 MB |

Context from the same metric code: CRNN val CER 0.0915 (its final numbers are
test CER 0.1002 / WER 0.3908; VLM test rows do not exist yet). Fine-tuning cut
CER 2.2x and collapsed the zero-shot repetition-loop failure (char insertions
12,544 -> 3,152), answering the "revisit greedy?" question: greedy stays.
Caveats carried with these rows: the fine-tuned val session's GPU is
**confirmed Tesla T4 (15.6 GB, torch 2.14.1+cu130)**; the zero-shot session's
check-cell output was never captured (same Colab free tier, stated as such).
The zero-shot row's model revision resolved only as "main", the fine-tuned row
is pinned to `66285546d2b821cf421d4f5eb2576359d3770cd3` (same snapshot window).
Fine-tuned latency (median 6.6 s vs zero-shot 2.9 s) was measured with the
LoRA adapter UNMERGED on the 4-bit base - state that in the thesis;
merge_and_unload would likely lower it but was not measured.

---

## Verify before training

The candidate named in the original project brief is **Qwen2.5-VL-3B-Instruct**
(<https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct>). It is a candidate, not a
decision. Check and **record each answer in `reports/experiment_log.md`**:

1. **Availability and licence.** Is it still published? What licence? Does it
   permit academic use and publishing results?
2. **Urdu suitability.** Does it produce anything sensible for Urdu Nastaliq at
   all? Run a handful of zero-shot examples on real UTRSet-Real line images
   before committing to it.
3. **Transformers version.** Which version supports this model class? Pin it.
4. **Memory, honestly measured.** Minimum practical VRAM for (a) inference and
   (b) LoRA fine-tuning, with the image resolution this project actually uses.
5. **Is PEFT/LoRA supported** for the required vision *and* language components?
6. **Would a smaller model be the realistic choice?**

If it does not fit the budget, **propose a smaller valid alternative**. The brief
explicitly allows this, and documenting the constraint is a legitimate, reportable
methodological decision - not a shortcoming.

---

## Hardware constraints - these are decided

- **Local GPU is a Quadro M620 with 2 GB VRAM.** A 3B model is ~6 GB in fp16.
  It cannot run there, let alone fine-tune. Never suggest otherwise.
- **All VLM work runs on a free cloud T4.** The user has stated they cannot
  pay for compute.
- **The free T4 (15 GB, Turing)** has **no bf16** and no flash-attention (needs
  Ampere+). Plan for fp16 and 4-bit quantisation (QLoRA). Vision tokens are
  memory-heavy, so image resolution is a real lever.
- **Platform: Kaggle Notebooks** (`notebooks/04_kaggle_vlm_printed.ipynb`),
  since Colab's free quota ran out on 2026-12-08 before any VLM run. Kaggle free
  tier serves the **same T4 device class** (~30 GPU-hours/week, T4 x2 - needs a
  phone-verified account, Internet On in session options), so the latency and
  memory columns stay comparable with the CRNN's T4 numbers. The Colab notebook
  (`03_colab_vlm_printed.ipynb`) stays valid for when the quota resets.
- Sessions die, on both platforms. On Colab, adapters go to Drive **every
  save**, not copied at the end (this exact mistake already cost a CRNN run).
  On Kaggle there is no Drive: only `/kaggle/working` can be downloaded, and an
  interactive session that dies takes it along - for the long runs use
  **Save Version > Save & Run All (Commit)**, and download results promptly.

---

## Fairness requirements - the experiment depends on these

The research question is a controlled comparison. These are not style preferences.

1. **Same examples.** Read the same manifests the CRNN used:
   `data/manifests/utrset_real_{train,val,test}.csv`. Do not re-split, do not
   re-sample, do not drop samples the CRNN kept.
2. **Same metric code.** Score with `src/evaluation/metrics.py` via
   `normalize_for_eval`. Do not write a second CER function.
3. **Normalization matters more for the VLM than for the CRNN.** Measured on the
   UTRSet-Real manifests (2026-12-08, all 11,151 records, raw labels): the ground
   truth contains **no Arabic Presentation Forms**, but it does contain **Arabic
   letter variants** that Urdu usually writes with different code points -
   U+0647 ARABIC HEH x498, U+064A ARABIC YEH x318, U+0624 WAW-HAMZA x228,
   U+0629 TEH MARBUTA x117, U+0623 ALEF-HAMZA x99 - and NFKC alone changes 101
   raw labels. A generative model will often emit the visually identical
   Urdu-preferred letter (ہ, ی) where the ground truth has the Arabic code
   point; without the shared variant folding it would be scored wrong for
   output a human cannot distinguish from correct. The CRNN cannot make this
   error class because it predicts from the training vocabulary. This asymmetry
   is exactly why normalization is shared, and it is worth stating in the thesis.
4. **No external language model on one side only.** The CRNN uses greedy CTC with
   no LM. Keep VLM generation settings plain and documented - no retrieval, no
   reranking, no second pass the CRNN does not get.
5. **Zero-shot and fine-tuned results are labelled separately.** Never call
   prompt-only inference "fine-tuning."
6. **One fixed, simple OCR instruction prompt.** Record it verbatim. Record every
   generation setting (temperature, max tokens, sampling). Prompt selection, if
   any, happens on **validation** data - never test.
7. **Output cleaning must be a documented rule**, applied identically to every
   sample. A VLM often adds "Here is the text:" or quotes. Strip it with a stated
   rule, not ad hoc per sample, and keep the raw generation alongside the cleaned
   one.
8. **Measure latency and peak GPU memory on the same device class as the CRNN's**
   measurements. The CRNN printed numbers exist on a Tesla T4 (12.7 ms/image at
   batch 1; training peak 2,827 MB), so the VLM must be measured on a T4 too.

---

## Planned steps

Work in this order; do not skip ahead.

1. **Verify** the candidate (the six questions above). Record answers.
2. **Load and run zero-shot** on a handful of real UTRSet-Real images. Save the
   predictions. Confirm the model produces Urdu at all.
3. **Zero-shot baseline** on the validation split, scored with the shared metrics.
   Save predictions. Label clearly as zero-shot.
4. **Confirm GPU memory** headroom for LoRA before attempting it.
5. **LoRA/PEFT fine-tune** on a small subset with a short run first. Only then a
   full run.
6. **Save** the exact base model ID and revision, the adapter, the prompt, all
   generation settings, and the logs.
7. **Evaluate once on test**, after selection is final: zero-shot and fine-tuned,
   one pass each, the same discipline the CRNN followed.
8. Report zero-shot and fine-tuned as separate rows next to the CRNN row.

---

## Files

| File | Purpose |
| --- | --- |
| `src/vlm/data.py` | manifests -> prompt/image/label records for the model |
| `src/vlm/generate.py` | loading, generation, documented output cleaning |
| `src/vlm/finetune.py` | QLoRA training (runs on a cloud T4, not locally) |
| `src/vlm/evaluate.py` | generation + shared metrics; `--label zero_shot/fine_tuned` |
| `configs/vlm_printed.yaml` | model id and revision, prompt, generation settings, LoRA config |
| `notebooks/03_colab_vlm_printed.ipynb` | Colab runner (parked: free quota exhausted 2026-12-08) |
| `notebooks/04_kaggle_vlm_printed.ipynb` | Kaggle runner - the active path |

`src/vlm/generate.py` loads in 4-bit on CUDA only; with `--device cpu` it falls
back to float32 with no quantisation (~15 GB RAM). That CPU path exists so the
pipeline can be smoke-tested without a GPU - its latency is never a reported
number, and fine-tuning stays GPU-only.

---

## A capability difference worth reporting

The CRNN reads **one pre-segmented text line**. A VLM can take a **full page** and
produce text directly, with no separate line-segmentation stage.

This does not show up in CER or WER - both models are evaluated on line images, so
the comparison stays controlled - but it is a real, practical difference that
belongs in the Discussion and Limitations sections. It is also a genuine strength
of the thesis: it shows the trade-off was understood rather than overlooked.

Do **not** fold full-page capability into the CER/WER tables. Mixing segmentation
into the comparison would mean a difference between the models could come from
segmentation errors rather than reading ability, which would defeat the entire
experimental design.
