"""Loading, greedy generation and the documented output-cleaning rule.

The heavy imports (transformers, peft, torch-CUDA paths) live INSIDE functions:
this module's `clean_output` must be importable in the local CPU-only
environment, where transformers is deliberately not installed.

### Generation settings are an experiment variable

They come from `configs/vlm_printed.yaml` and nowhere else: greedy decoding
(`do_sample: false`), a fixed `max_new_tokens`, one fixed instruction prompt.
Greedy is the deliberate counterpart of the CRNN's greedy CTC - no beams, no
sampling, no reranking (project rule 9).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# Matching quote pairs a chat model likes to wrap its answer in. Each entry is
# (opening, closing). Guillemets included because Urdu text uses them.
_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),  # “ ”
    ("‘", "’"),  # ‘ ’
    ("«", "»"),  # « »
)

_WHITESPACE_RUN = re.compile(r"\s+")


def clean_output(raw: str) -> str:
    """THE output-cleaning rule, applied identically to every sample.

    Documented here once, so it can be stated in the thesis verbatim:

    1. Strip leading/trailing whitespace.
    2. If the WHOLE remaining string is wrapped in one matching quote pair,
       unwrap it once.
    3. Collapse every internal whitespace run (including newlines) to a single
       space - a line transcription contains no newlines, and the shared
       normalizer treats a space run the same way.

    Nothing else. No prefix stripping by pattern-matching on content: if the
    model chats instead of transcribing, that is a model error and gets scored
    as one. The raw generation is kept beside the cleaned one in every
    predictions file, so the rule's effect stays auditable.
    """
    text = raw.strip()
    for opening, closing in _QUOTE_PAIRS:
        if len(text) >= 2 and text.startswith(opening) and text.endswith(closing):
            text = text[len(opening) : -len(closing)].strip()
            break  # unwrap at most once
    return _WHITESPACE_RUN.sub(" ", text)


def load_model_and_processor(
    model_cfg: dict[str, Any],
    adapter_path: Path | None = None,
    device: str = "cuda",
) -> tuple[Any, Any, str]:
    """Load the model (optionally 4-bit, optionally with a LoRA adapter).

    Returns (model, processor, resolved_revision). The resolved revision is the
    actual commit the weights came from - record it in the experiment log; a
    bare model name is not reproducible.
    """
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig
    from transformers import Qwen2_5_VLForConditionalGeneration

    model_id = model_cfg["id"]
    revision = model_cfg.get("revision") or None

    processor = AutoProcessor.from_pretrained(
        model_id,
        revision=revision,
        min_pixels=int(model_cfg["min_pixels"]),
        max_pixels=int(model_cfg["max_pixels"]),
    )

    quantization = None
    if device == "cuda" and bool(model_cfg.get("load_in_4bit", False)):
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            # fp16 compute: the T4 has no bf16.
            bnb_4bit_compute_dtype=torch.float16,
        )

    # On CPU: bitsandbytes is CUDA-only, and fp16 CPU kernels are missing or
    # very slow, so the weights load in float32 (~15 GB RAM for the 3B model).
    # The CPU path is for pipeline smokes only; its latency is never a result.
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization,
        # transformers v5 renamed torch_dtype -> dtype (works since 4.56).
        dtype=dtype,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        device_map={"": 0} if device == "cuda" else None,
    )

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()

    # What actually got loaded, for the log. transformers v5 stopped exposing
    # config._commit_hash reliably (observed 2026-12-09: it resolved only as
    # "main"), so ask the Hub for the concrete commit sha instead.
    commit = getattr(model.config, "_commit_hash", None)
    if not commit or commit == "main":
        try:
            from huggingface_hub import model_info

            commit = model_info(model_id, revision=revision).sha
        except Exception:
            commit = revision or "main"
    return model, processor, str(commit)


def generate_one(
    model: Any,
    processor: Any,
    image: Any,
    instruction: str,
    generation_cfg: dict[str, Any],
) -> str:
    """Greedy generation for one line image. Returns the RAW text."""
    import torch

    from src.vlm.data import build_messages

    messages = build_messages(image, instruction)
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=bool(generation_cfg.get("do_sample", False)),
            max_new_tokens=int(generation_cfg["max_new_tokens"]),
        )
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    return processor.decode(new_tokens, skip_special_tokens=True)
