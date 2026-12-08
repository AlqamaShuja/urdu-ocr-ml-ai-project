"""QLoRA fine-tune of the VLM on the printed training manifest. Colab GPU only.

    # short run first (the overfit-test discipline, scaled up):
    python -m src.vlm.finetune --config configs/vlm_printed.yaml \
        --limit-train 200 --max-steps 50 --adapters-dir "$ADAPTER_DIR"

    # full run:
    python -m src.vlm.finetune --config configs/vlm_printed.yaml \
        --adapters-dir "$ADAPTER_DIR"

`--adapters-dir` must point at GOOGLE DRIVE in Colab. The adapter is saved there
every `save_every_steps` optimizer steps, so a dead session costs minutes, not
the run - the mistake that once cost a CRNN run is not getting repeated here.

### What this script guarantees

- **The test manifest is never opened.** Only the training split is read here;
  validation scoring happens in src/vlm/evaluate.py, and test only at the very
  end, once per label.
- **The vision tower stays frozen** (config `lora.freeze_vision`): LoRA attaches
  only to the language model's attention and MLP projections. The concrete
  module names are resolved at runtime (`lora_target_modules`), so a
  transformers refactor cannot silently change what is trained.
- **The base model is untouched.** Only the LoRA adapter trains and only it is
  saved; the frozen base plus the saved adapter reproduces the model.
- **4-bit NF4 base, fp16 compute** - the QLoRA recipe, within a T4's 15 GB.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vlm.data import build_messages, load_line_image, read_manifest  # noqa: E402

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


def load_config(path: Path) -> dict:
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def lora_target_modules(model, suffixes: list[str]) -> list[str]:
    """Full names of the LANGUAGE-side Linear modules LoRA should wrap.

    Selected by suffix among transformer layers, excluding anything under the
    vision tower ("visual" in Qwen2.5-VL). Resolving names at runtime instead of
    hardcoding them survives transformers' periodic renaming of submodules.
    """
    import torch.nn as nn

    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and ".layers." in name
        and "visual" not in name
        and any(name.endswith(f".{suffix}") for suffix in suffixes)
    ]
    if not names:
        raise RuntimeError(
            "no LoRA target modules matched - the model's module names have "
            "changed; inspect model.named_modules() and update the suffix list"
        )
    return names


def encode_example(processor, image, instruction: str, reference: str, device):
    """Tokenize one (image, instruction) -> reference pair for causal training.

    The loss must cover ONLY the reference tokens: everything up to and
    including the generation prompt is context, not something to learn to emit.
    Both tokenizations use the same image, so the expanded image tokens are
    identical and the prompt length lines up.
    """
    messages = build_messages(image, instruction)
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    full_messages = messages + [
        {"role": "assistant", "content": [{"type": "text", "text": reference}]}
    ]
    full_text = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    inputs = processor(text=[full_text], images=[image], return_tensors="pt")
    prompt_ids = processor(text=[prompt_text], images=[image], return_tensors="pt")
    prompt_length = prompt_ids["input_ids"].shape[1]

    labels = inputs["input_ids"].clone()
    labels[:, :prompt_length] = -100  # ignore the prompt; learn only the answer
    inputs["labels"] = labels
    return {key: value.to(device) for key, value in inputs.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapters-dir", type=Path, default=None,
                        help="where the adapter lands; in Colab this MUST be on Drive")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="optimizer steps; overrides the config")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
        get_cosine_schedule_with_warmup,
    )

    if not torch.cuda.is_available():
        sys.exit("No CUDA device. Fine-tuning runs on Colab, never locally (rule 5).")

    config = load_config(args.config)
    model_cfg, data_cfg = config["model"], config["data"]
    lora_cfg, train_cfg = config["lora"], config["train"]
    run_name = args.run_name or config["run_name"]
    limit_train = args.limit_train if args.limit_train is not None else train_cfg.get("limit_train")
    max_steps = args.max_steps if args.max_steps is not None else train_cfg.get("max_steps")

    seed = int(train_cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    records = read_manifest(
        manifests_dir=PROJECT_ROOT / data_cfg["manifests_dir"],
        dataset=data_cfg["dataset"],
        split="train",  # the only split this script ever opens
        text_column=data_cfg["text_column"],
        project_root=PROJECT_ROOT,
        limit=limit_train,
    )

    processor = AutoProcessor.from_pretrained(
        model_cfg["id"],
        revision=model_cfg.get("revision") or None,
        min_pixels=int(model_cfg["min_pixels"]),
        max_pixels=int(model_cfg["max_pixels"]),
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_cfg["id"],
        revision=model_cfg.get("revision") or None,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # T4: no bf16
        ),
        # transformers v5 renamed torch_dtype -> dtype (works since 4.56).
        dtype=torch.float16,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    targets = lora_target_modules(model, list(lora_cfg["target_suffixes"]))
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=targets,
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA modules wrapped : {len(targets)} (language side only)")
    print(f"trainable parameters : {trainable:,} of {total:,} "
          f"({100 * trainable / total:.2f}%)")

    grad_accum = int(train_cfg["grad_accum"])
    epochs = int(train_cfg["epochs"])
    micro_steps_per_epoch = len(records)
    planned_optimizer_steps = (micro_steps_per_epoch * epochs) // grad_accum
    if max_steps:
        planned_optimizer_steps = min(planned_optimizer_steps, int(max_steps))

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(planned_optimizer_steps * float(train_cfg["warmup_ratio"]))),
        num_training_steps=planned_optimizer_steps,
    )
    scaler = torch.cuda.amp.GradScaler()

    adapters_root = args.adapters_dir or PROJECT_ROOT / config["output"]["adapters_dir"]
    adapter_dir = Path(adapters_root) / run_name
    adapter_dir.mkdir(parents=True, exist_ok=True)
    log_path = adapter_dir / "train_log.csv"
    log_handle = log_path.open("w", encoding="utf-8", newline="")
    log_writer = csv.writer(log_handle)
    log_writer.writerow(["optimizer_step", "loss", "lr", "elapsed_s", "peak_memory_mb"])

    print(f"train records        : {len(records)}"
          + ("  (LIMITED - short run, not the real one)" if limit_train else ""))
    print(f"effective batch      : {grad_accum} (batch 1 x accumulation)")
    print(f"planned optim steps  : {planned_optimizer_steps}")
    print(f"adapter + log into   : {adapter_dir}")
    print(f"save every           : {int(train_cfg['save_every_steps'])} optimizer steps")

    def save_adapter() -> None:
        model.save_pretrained(adapter_dir)
        (adapter_dir / "run_record.json").write_text(
            json.dumps(
                {
                    "run_name": run_name,
                    "base_model": model_cfg["id"],
                    "revision_requested": model_cfg.get("revision"),
                    "config": config,
                    "limit_train": limit_train,
                    "max_steps": max_steps,
                    "optimizer_step": optimizer_step,
                    "seed": seed,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    height = int(data_cfg["image_height"])
    instruction = config["prompt"]["instruction"]
    grad_clip = float(train_cfg["grad_clip"])
    save_every = int(train_cfg["save_every_steps"])
    log_every = int(train_cfg["log_every_steps"])

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    optimizer_step = 0
    accumulated = 0
    running_loss = 0.0
    model.train()
    done = False

    for epoch in range(1, epochs + 1):
        order = list(range(len(records)))
        random.Random(seed + epoch).shuffle(order)
        for position, index in enumerate(order):
            record = records[index]
            image = load_line_image(record.image_path, height)
            inputs = encode_example(processor, image, instruction, record.reference, model.device)

            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**inputs).loss / grad_accum
            if not torch.isfinite(loss):
                print(f"\nSTOP: non-finite loss at optimizer step {optimizer_step}, "
                      f"image {record.image_id}. Nothing was saved for this step.")
                log_handle.close()
                return 1
            scaler.scale(loss).backward()
            running_loss += float(loss.detach()) * grad_accum
            accumulated += 1

            if accumulated == grad_accum:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), max_norm=grad_clip
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                accumulated = 0

                if optimizer_step % log_every == 0:
                    mean_loss = running_loss / (log_every * grad_accum)
                    running_loss = 0.0
                    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024))
                    elapsed = time.perf_counter() - started
                    print(f"step {optimizer_step:>5}/{planned_optimizer_steps}  "
                          f"loss {mean_loss:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                          f"{elapsed:,.0f}s  peak {peak_mb} MB", flush=True)
                    log_writer.writerow([optimizer_step, f"{mean_loss:.6f}",
                                         f"{scheduler.get_last_lr()[0]:.6e}",
                                         f"{elapsed:.1f}", peak_mb])
                    log_handle.flush()

                if optimizer_step % save_every == 0:
                    save_adapter()
                    print(f"  adapter saved at step {optimizer_step}", flush=True)

                if max_steps and optimizer_step >= int(max_steps):
                    done = True
                    break
        if done:
            break

    save_adapter()
    log_handle.close()
    elapsed = time.perf_counter() - started
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024))
    print(f"\nfinished: {optimizer_step} optimizer steps in {elapsed / 60:.1f} min, "
          f"peak GPU memory {peak_mb} MB")
    print(f"adapter: {adapter_dir}")
    print("Next: score it on VALIDATION with src/vlm/evaluate.py --label fine_tuned. "
          "Test waits until selection is final.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
