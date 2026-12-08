"""Manifest records and the image-loading convention for the VLM.

Both models read the SAME manifests (`data/manifests/utrset_real_*.csv`), so they
are guaranteed to see identical examples. This module is deliberately free of
transformers imports: it runs in the local CPU-only environment, which is where
it can be smoke-tested cheaply.

### The image convention, and why

Line images are resized to **height 64 with the aspect ratio kept** - the same
input convention the CRNN uses. The two models still preprocess differently
beyond that (the CRNN standardises grey pixels, the VLM's processor patches and
rescales), and that is fine: preprocessing is part of each model. What must NOT
differ is which pixels of which examples they are shown.

The stored text is in logical order and is never reversed (project rule 4).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Record:
    """One manifest row, as the VLM consumes it."""

    image_id: str
    image_path: Path  # absolute
    reference: str    # the text_column the config names (normally text_normalized)
    text_raw: str


def read_manifest(
    manifests_dir: Path,
    dataset: str,
    split: str,
    text_column: str,
    project_root: Path,
    limit: int | None = None,
) -> list[Record]:
    """Read one split's manifest into records, in manifest order."""
    path = Path(manifests_dir) / f"{dataset}_{split}.csv"
    records: list[Record] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            records.append(
                Record(
                    image_id=row["image_id"],
                    image_path=(Path(project_root) / row["image_path"]).resolve(),
                    reference=row[text_column],
                    text_raw=row["text_raw"],
                )
            )
            if limit is not None and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"empty manifest: {path}")
    return records


def load_line_image(path: Path, target_height: int) -> Image.Image:
    """Load a line image and resize it to the project height, aspect kept.

    RGB, because vision towers expect three channels even for grey scans.
    """
    with Image.open(path) as handle:
        image = handle.convert("RGB")
        width, height = image.size
    if height != target_height:
        new_width = max(1, round(width * target_height / height))
        image = image.resize((new_width, target_height), Image.Resampling.LANCZOS)
    return image


def build_messages(image: Image.Image, instruction: str) -> list[dict]:
    """The chat structure Qwen2.5-VL's processor expects: one image, one fixed
    instruction. Nothing else goes into the prompt - no examples, no system
    persona - so there is nothing to tune."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ],
        }
    ]
