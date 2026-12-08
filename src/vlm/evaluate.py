"""Evaluate the VLM on a split with the SHARED metrics - zero-shot or fine-tuned.

    # zero-shot baseline on validation (Colab GPU):
    python -m src.vlm.evaluate --config configs/vlm_printed.yaml \
        --split val --label zero_shot

    # fine-tuned, with a LoRA adapter:
    python -m src.vlm.evaluate --config configs/vlm_printed.yaml \
        --split val --label fine_tuned --adapter outputs/vlm_adapters/vlm_printed

The split, the label and the adapter must agree with what you are claiming:
`--label fine_tuned` without `--adapter` (or the reverse) is refused, so a
prompt-only run can never be written down as "fine-tuned" (project rule 3).

**Test runs once.** `--split test` prints a loud banner; it is for the single
final evaluation per label, after all selection is finished on validation.

Scoring is `src.evaluation.metrics.evaluate` - the same code that scored the
CRNN. Predictions (raw AND cleaned) go to a CSV, metrics to a JSON, latency is
measured at batch size 1 with the device stated, peak GPU memory is recorded.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import evaluate as score, per_sample_cer  # noqa: E402
from src.vlm.data import load_line_image, read_manifest  # noqa: E402
from src.vlm.generate import clean_output, generate_one, load_model_and_processor  # noqa: E402

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

# Latency is reported over the samples after these: the first generations pay
# one-off CUDA/cudnn/allocator costs that are not the model's speed.
LATENCY_WARMUP = 3


def load_config(path: Path) -> dict:
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--label", required=True, choices=["zero_shot", "fine_tuned"])
    parser.add_argument("--adapter", type=Path, default=None,
                        help="LoRA adapter directory; required with --label fine_tuned")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N records - smoke runs only, never a result")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="override the output directories (e.g. a Drive path)")
    args = parser.parse_args()

    if args.label == "fine_tuned" and args.adapter is None:
        sys.exit("--label fine_tuned requires --adapter. Prompt-only inference is zero_shot.")
    if args.label == "zero_shot" and args.adapter is not None:
        sys.exit("--adapter given but --label zero_shot. A run with an adapter is fine_tuned.")

    if args.split == "test":
        print("=" * 72)
        print("TEST SPLIT. This is the one final evaluation for label "
              f"'{args.label}'. If selection is not finished, stop now.")
        print("=" * 72)

    config = load_config(args.config)
    data_cfg = config["data"]

    records = read_manifest(
        manifests_dir=PROJECT_ROOT / data_cfg["manifests_dir"],
        dataset=data_cfg["dataset"],
        split=args.split,
        text_column=data_cfg["text_column"],
        project_root=PROJECT_ROOT,
        limit=args.limit,
    )

    print(f"model     : {config['model']['id']}")
    print(f"label     : {args.label}" + (f"  adapter: {args.adapter}" if args.adapter else ""))
    print(f"split     : {args.split}  ({len(records)} records"
          + (", LIMITED - not a result" if args.limit else "") + ")")
    print(f"prompt    : {config['prompt']['instruction']!r}")
    print(f"generation: {config['generation']}")

    model, processor, revision = load_model_and_processor(
        config["model"], adapter_path=args.adapter, device=args.device
    )
    print(f"resolved revision: {revision}  <- record this in the experiment log")

    import torch

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    height = int(data_cfg["image_height"])
    instruction = config["prompt"]["instruction"]
    references: list[str] = []
    raw_outputs: list[str] = []
    predictions: list[str] = []
    latencies_ms: list[float] = []

    for index, record in enumerate(records):
        image = load_line_image(record.image_path, height)
        started = time.perf_counter()
        raw = generate_one(model, processor, image, instruction, config["generation"])
        elapsed_ms = (time.perf_counter() - started) * 1000
        if index >= LATENCY_WARMUP:
            latencies_ms.append(elapsed_ms)

        references.append(record.reference)
        raw_outputs.append(raw)
        predictions.append(clean_output(raw))

        if (index + 1) % 25 == 0 or index + 1 == len(records):
            print(f"  {index + 1}/{len(records)}  ({elapsed_ms:.0f} ms)", flush=True)

    # One call to the SHARED scorer, exactly as src/crnn/evaluate.py does it.
    # EvalResult carries the normalized (primary) and raw (stricter secondary)
    # numbers itself.
    result = score(references, predictions)
    sample_cers = per_sample_cer(references, predictions)

    peak_mb = None
    if args.device == "cuda":
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024))

    run_name = config["run_name"]
    out_root = args.out_dir or PROJECT_ROOT / "outputs"
    predictions_dir = Path(out_root) / "predictions"
    metrics_dir = Path(out_root) / "metrics"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{run_name}_{args.label}_{args.split}" + ("_limited" if args.limit else "")
    predictions_path = predictions_dir / f"{stem}.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "reference", "raw_generation", "prediction"])
        for record, raw, prediction in zip(records, raw_outputs, predictions):
            writer.writerow([record.image_id, record.reference, raw, prediction])

    metrics = {
        "run_name": run_name,
        "label": args.label,
        "split": args.split,
        "limit": args.limit,
        "n_samples": len(records),
        "model_id": config["model"]["id"],
        "resolved_revision": revision,
        "adapter": str(args.adapter) if args.adapter else None,
        "prompt": instruction,
        "generation": config["generation"],
        "exact_matches": sum(r == p for r, p in zip(references, predictions)),
        **result.as_row(),
        "latency_ms_mean_batch1": round(statistics.mean(latencies_ms), 1) if latencies_ms else None,
        "latency_ms_median_batch1": round(statistics.median(latencies_ms), 1) if latencies_ms else None,
        "latency_device": args.device,
        "peak_gpu_memory_mb": peak_mb,
    }
    metrics_path = metrics_dir / f"{stem}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(result.summary())
    print(f"exact: {metrics['exact_matches']}/{len(records)}")
    worst = sorted(range(len(records)), key=lambda i: sample_cers[i], reverse=True)[:5]
    print("worst five samples by per-sample CER (error analysis, not a metric):")
    for index in worst:
        print(f"  {records[index].image_id}  CER {sample_cers[index]:.3f}")
        print(f"    ref : {references[index]}")
        print(f"    pred: {predictions[index]}")
    if latencies_ms:
        print(f"latency: mean {metrics['latency_ms_mean_batch1']} ms, "
              f"median {metrics['latency_ms_median_batch1']} ms (batch 1, {args.device})")
    if peak_mb is not None:
        print(f"peak GPU memory: {peak_mb} MB")
    print(f"predictions: {predictions_path}")
    print(f"metrics    : {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
