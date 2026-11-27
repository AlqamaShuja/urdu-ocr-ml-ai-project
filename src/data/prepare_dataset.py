"""Build project manifests from a raw dataset.

    python -I -m src.data.prepare_dataset --dataset nust_uhwr \
        --root data/raw/nust_uhwr/UHWR --out data/manifests

A manifest is one CSV per split, and it is the single source of truth for every
later step. The CRNN loader and the VLM loader both read these files, so the two
models are guaranteed to see the same examples.

Columns written:

| Column            | Meaning |
| ----------------- | ------- |
| `image_id`        | file name, e.g. `04746.jpg` |
| `image_path`      | path relative to the project root, forward slashes |
| `split`           | train / val / test, as published by the dataset |
| `domain`          | printed / handwritten |
| `granularity`     | word / line |
| `text_raw`        | the transcription exactly as shipped |
| `text_normalized` | `normalize_for_eval(text_raw)` |
| `n_chars_raw`     | length of `text_raw` |
| `n_chars_norm`    | length of `text_normalized` |
| `width`, `height` | pixel dimensions |

Both the raw and the normalized text are kept. The raw column means the
normalization decision can be revisited later without re-reading the dataset, and
it backs the stricter raw-text metric the project brief asks for.

Exclusions are declared in `EXCLUSIONS` below rather than applied silently, and
every excluded record is reported in the build summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.normalize_text import normalize_for_eval  # noqa: E402

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

SPLITS = ("train", "val", "test")

FIELDNAMES = [
    "image_id",
    "image_path",
    "split",
    "domain",
    "granularity",
    "text_raw",
    "text_normalized",
    "n_chars_raw",
    "n_chars_norm",
    "width",
    "height",
]


@dataclass(frozen=True)
class Exclusion:
    image_id: str
    split: str
    reason: str


# Decided during the 2026-11-02 audit; see reports/dataset_card.md for the
# evidence behind each one.
EXCLUSIONS: dict[str, tuple[Exclusion, ...]] = {
    "nust_uhwr": (
        Exclusion(
            image_id="04745.jpg",
            split="val",
            reason=(
                "byte-identical to training image 04746.jpg (MD5 "
                "b0b7bf6baf997080550f0dff00e2891e) and its label does not match its "
                "image. Visual inspection confirmed the image shows the TRAIN label, "
                "so this validation record is mislabelled. Excluding it closes a "
                "train/validation leak and removes a record that would penalise a "
                "correct reading."
            ),
        ),
    ),
    "utrset_real": (
        # Ten training records cannot produce enough CTC frames at height 64.
        # Five of them are not text lines at all - they are taller than they are
        # wide, so they are block or page crops that slipped into the release.
        Exclusion(
            image_id="031_001_0.jpg",
            split="*",
            reason=(
                "656x1228 px: resized to height 64 it is only 34 px wide, giving "
                "8 CTC frames for a label needing 11. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="030_001_2.jpg",
            split="*",
            reason=(
                "516x781 px: resized to height 64 it is only 42 px wide, giving "
                "10 CTC frames for a label needing 18. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="043_015_13.jpg",
            split="*",
            reason=(
                "1749x354 px: resized to height 64 it is only 316 px wide, giving "
                "79 CTC frames for a label needing 89. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="043_019_3.jpg",
            split="*",
            reason=(
                "1748x288 px: resized to height 64 it is only 388 px wide, giving "
                "97 CTC frames for a label needing 105. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="043_019_0.jpg",
            split="*",
            reason=(
                "1728x308 px: resized to height 64 it is only 359 px wide, giving "
                "89 CTC frames for a label needing 96. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="011_005_0.jpg",
            split="*",
            reason=(
                "1289x817 px: resized to height 64 it is only 101 px wide, giving "
                "25 CTC frames for a label needing 32. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="025_010_13.jpg",
            split="*",
            reason=(
                "839x562 px: resized to height 64 it is only 96 px wide, giving "
                "24 CTC frames for a label needing 34. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="125_023_18.jpg",
            split="*",
            reason=(
                "1784x173 px: resized to height 64 it is only 660 px wide, giving "
                "165 CTC frames for a label needing 182. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="009_003_0.jpg",
            split="*",
            reason=(
                "251x195 px: resized to height 64 it is only 82 px wide, giving "
                "20 CTC frames for a label needing 21. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
        Exclusion(
            image_id="028_009_14.jpg",
            split="*",
            reason=(
                "1893x161 px: resized to height 64 it is only 752 px wide, giving "
                "188 CTC frames for a label needing 196. The CTC loss would be "
                "infinite. All ten such records are in train; none is in test."
            ),
        ),
    ),
}

# UTRSet-Real ships no validation split, so one is carved out of training.
# It is cut by BOOK, never by line: image names are BOOK_PAGE_LINE.jpg, and lines
# from one page share a scan, a font and a typesetter. Splitting by line would put
# near-identical lines on both sides and make validation optimistic. The authors
# split train and test the same way - 108 books against 23, with no book in both.
UTRSET_VAL_FRACTION = 0.10
UTRSET_VAL_SEED = 42

# "<path><whitespace><label>". Not a tab split: 18 training lines separate with a
# space, and 12 labels contain a stray tab of their own.
UTRSET_LINE = re.compile(r"^(\S+\.jpg)\s+(.*)$", re.IGNORECASE)
UTRSET_NAME = re.compile(r"^(\d+)_(\d+)_(\d+)\.jpg$", re.IGNORECASE)

DATASET_META = {
    "nust_uhwr": {"domain": "handwritten", "granularity": "line"},
    "utrset_real": {"domain": "printed", "granularity": "line"},
}


def read_split(root: Path, split: str) -> list[tuple[str, str]]:
    """Read one shipped manifest. Format: relative/path<TAB>transcription.

    The shipped files have no trailing newline, so splitting on newline and
    skipping blanks is the correct way to count them; `wc -l` under-reports by one.
    """
    path = root / f"{split}.txt"
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        rel_path, _, label = line.partition("\t")
        if not _:
            raise ValueError(f"{path.name}: line without a tab separator: {line[:60]!r}")
        rows.append((rel_path.strip(), label))
    return rows


def read_nust_uhwr(root: Path) -> dict[str, list[tuple[str, str]]]:
    """NUST-UHWR ships train.txt, val.txt and test.txt beside the images."""
    return {split: read_split(root, split) for split in SPLITS}


def _carve_val_by_book(
    records: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """Split training records into train and validation along book boundaries.

    Whole books move to validation, never individual lines: see the note on
    UTRSET_VAL_FRACTION. Books are shuffled with a fixed seed and taken until the
    target line count is reached, so the split is identical on every machine and
    on every rebuild.
    """
    by_book: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for rel, label in records:
        match = UTRSET_NAME.match(Path(rel).name)
        if not match:
            raise ValueError(f"image name does not follow BOOK_PAGE_LINE.jpg: {rel}")
        by_book[match.group(1)].append((rel, label))

    books = sorted(by_book)
    shuffled = list(books)
    random.Random(UTRSET_VAL_SEED).shuffle(shuffled)

    target = round(len(records) * UTRSET_VAL_FRACTION)
    val_books: list[str] = []
    held = 0
    for book in shuffled:
        if held >= target:
            break
        val_books.append(book)
        held += len(by_book[book])

    chosen = set(val_books)
    train = [row for book in books if book not in chosen for row in by_book[book]]
    val = [row for book in sorted(chosen) for row in by_book[book]]
    return train, val, sorted(chosen)


def read_utrset_real(root: Path) -> dict[str, list[tuple[str, str]]]:
    """UTRSet-Real ships train/gt.txt and test/gt.txt, and no validation split.

    Paths inside each gt.txt are relative to that split's folder, and both splits
    happen to name their image folder "test", so the stored path keeps the split
    prefix: train/test/051_016_0.jpg.
    """
    shipped: dict[str, list[tuple[str, str]]] = {}
    for split in ("train", "test"):
        path = root / split / "gt.txt"
        records: list[tuple[str, str]] = []
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
            if not line.strip():
                continue
            match = UTRSET_LINE.match(line)
            if not match:
                raise ValueError(f"{path}: line {number} has no image name: {line[:60]!r}")
            records.append((f"{split}/{match.group(1).strip()}", match.group(2)))
        shipped[split] = records

    train, val, val_books = _carve_val_by_book(shipped["train"])
    print(f"  validation carved from train: {len(val)} lines from {len(val_books)} books")
    print(f"    books held out: {', '.join(val_books)}")
    print()
    return {"train": train, "val": val, "test": shipped["test"]}


READERS = {
    "nust_uhwr": read_nust_uhwr,
    "utrset_real": read_utrset_real,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_META))
    parser.add_argument("--root", required=True, type=Path, help="extracted dataset root")
    parser.add_argument("--out", required=True, type=Path, help="manifest output directory")
    args = parser.parse_args()

    root: Path = args.root.resolve()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = DATASET_META[args.dataset]
    exclusions = {(e.split, e.image_id): e for e in EXCLUSIONS.get(args.dataset, ())}
    applied: list[Exclusion] = []

    print(f"Building manifests for {args.dataset}")
    print(f"  source : {root}")
    print(f"  output : {out_dir.resolve()}")
    print()

    summary: dict[str, dict[str, object]] = {}
    shipped = READERS[args.dataset](root)

    for split in SPLITS:
        rows = shipped[split]
        written = 0
        char_counter: Counter[str] = Counter()
        normalized_changed = 0

        out_path = out_dir / f"{args.dataset}_{split}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
            writer.writeheader()

            for rel_path, text_raw in rows:
                image_id = Path(rel_path).name
                # "*" means the record is dropped wherever it lands. Needed when
                # a split is derived here rather than shipped, as UTRSet-Real's
                # validation split is.
                hit = exclusions.get((split, image_id)) or exclusions.get(("*", image_id))
                if hit is not None:
                    applied.append(hit)
                    continue

                image_path = root / rel_path
                if not image_path.is_file():
                    raise FileNotFoundError(f"{split}: manifest references missing {image_path}")

                with Image.open(image_path) as img:
                    width, height = img.width, img.height

                text_normalized = normalize_for_eval(text_raw)
                if text_normalized != text_raw:
                    normalized_changed += 1
                char_counter.update(text_normalized)

                writer.writerow(
                    {
                        "image_id": image_id,
                        # Stored relative to the project root with forward slashes, so
                        # the same manifest works on Windows locally and on Linux in Colab.
                        "image_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                        "split": split,
                        "domain": meta["domain"],
                        "granularity": meta["granularity"],
                        "text_raw": text_raw,
                        "text_normalized": text_normalized,
                        "n_chars_raw": len(text_raw),
                        "n_chars_norm": len(text_normalized),
                        "width": width,
                        "height": height,
                    }
                )
                written += 1

        summary[split] = {
            "shipped_records": len(rows),
            "written": written,
            "excluded": len(rows) - written,
            "labels_changed_by_normalization": normalized_changed,
            "distinct_chars_after_normalization": len(char_counter),
        }
        print(f"  {split:5}  {written:>6} rows  "
              f"(from {len(rows)} shipped, {len(rows) - written} excluded)  "
              f"-> {out_path.name}")

    print()
    if applied:
        print(f"Exclusions applied ({len(applied)}):")
        for exclusion in applied:
            print(f"  - {exclusion.image_id} from {exclusion.split}")
            print(f"    {exclusion.reason}")
        print()

    declared = {e.image_id for e in EXCLUSIONS.get(args.dataset, ())}
    missed = declared - {e.image_id for e in applied}
    if missed:
        print(f"WARNING: these declared exclusions were never matched: {sorted(missed)}. "
              "The source data may have changed.")
        print()

    total = sum(int(s["written"]) for s in summary.values())
    print(f"Total rows written: {total}")

    # A machine-readable record of what this build did, so a results table can
    # cite exact counts without re-deriving them.
    build_record = {
        "dataset": args.dataset,
        "source_root": str(root),
        "domain": meta["domain"],
        "granularity": meta["granularity"],
        "normalization": "normalize_for_eval (NFKC + invisible removal + Arabic variant folding + whitespace collapse)",
        "splits": summary,
        "total_rows": total,
        "exclusions": [
            {"image_id": e.image_id, "split": e.split, "reason": e.reason} for e in applied
        ],
    }
    record_path = out_dir / f"{args.dataset}_build.json"
    record_path.write_text(json.dumps(build_record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Build record: {record_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
