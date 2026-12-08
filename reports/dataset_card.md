# Dataset card

**Scope note (2026-12-08):** the project is now **printed-only**. This card
documents **UTRSet-Real**, the one dataset in use. Until 2026-12-08 it also
documented NUST-UHWR (handwritten) and the earlier printed candidates
(IIIT Synthetic-R-Urdu, IIIT-Urdu); those sections - including the NUST-UHWR
audit findings, its label-conflict and mislabelled-record evidence, and the
original normalization measurements - were removed with the handwritten domain
and live in git history (last full version: commit `feb170e`) and in
`reports/experiment_log.md`. Nothing in them was found to be wrong.

---

## UTRSet-Real (printed) - the dataset in use

Chosen on 2026-11-22, replacing IIIT Synthetic-R-Urdu for the printed domain.
The reasons are in `reports/experiment_log.md` (2026-11-22). In short: the IIIT
download server is unreachable, that dataset states no licence at all while this
repository is public, and UTRSet-Real is line-level real scans.

- **Source:** the UTRNet project, <https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition>
- **Paper:** Abdur Rahman, Arjun Ghosh, Chetan Arora. *UTRNet: High-Resolution
  Urdu Text Recognition In Printed Documents.* ICDAR 2023.
  <https://arxiv.org/abs/2306.15782>
- **Date accessed:** 2026-11-22
- **Licence:** **CC BY-NC-SA 4.0** (obligations, and how the committed manifests
  meet them, are set out in `data/manifests/DATA_LICENCES.md`), stated in the
  repository README, "for Noncommercial (academic & research) purposes only".
  A Master's thesis is within that. Attribution and ShareAlike apply, so the
  paper must be cited and any redistributed derivative - including trained
  weights and LoRA adapters - carries the same licence.
- **Archive:** `UTRSet-Real.zip`, **211,701,799 bytes**, MD5
  `38992ee7031c39bd61755ffc60aaf992`. Measured on disk 2026-11-22.
- **Domain:** printed, **real scanned pages** - not synthetic. Scans of Urdu
  books, acknowledged in the repository to the Rekhta Foundation and a private
  collection.
- **Granularity:** line level.

### Measured on disk, 2026-11-22

| | value |
| --- | --- |
| images | 11,161 jpg |
| shipped splits | train 9,065, test 2,096. **No validation split.** |
| image height | **not fixed**: 322 distinct heights in train, 232 in test |
| width range | 34-2,356 px (train), 72-2,248 px (test) |
| distinct characters | 156 across both splits |
| characters in test but not train | **0** |
| exact duplicate images across train/test | **0** |
| identical transcriptions across train/test | 30, mostly bare numerals such as the digit 1 |

### Ground-truth format, and two defects in it

`train/gt.txt` and `test/gt.txt` map an image path to its transcription.
Tab-separation is **not reliable**:

- **18 training lines separate the name from the label with a space, not a tab.**
- **12 training labels contain a stray tab inside the text itself.**

Splitting on the first tab therefore mis-parses 30 records - it silently produced
12 "missing images" whose names had the label glued on. `src/data/prepare_dataset.py`
instead takes the file name as the first whitespace-delimited token, which parses
all 11,161 records with none missing.

Both splits name their image folder `test`, so a stored path reads
`train/test/051_016_0.jpg`. That is the dataset's own quirk, not an error.

### How the splits were made

The authors split **by book**: 108 books in train, 23 in test, **no book in
both**. Image names are `BOOK_PAGE_LINE.jpg`.

No validation split is shipped, so one is carved out of train **by book**, never
by line: lines from one page share a scan, a font and a typesetter, so a
line-level split would put near-identical lines on both sides and make validation
optimistic. Twelve books are held out with a fixed seed (`UTRSET_VAL_SEED = 42`),
giving **986 lines**, close to the 10% target. The carve is deterministic and
reproduces on any machine.

**Usable counts: 8,069 train / 986 val / 2,096 test = 11,151.**

### Exclusions - 10 records, all in train

Ten training records cannot produce enough CTC frames once resized to height 64,
which would make the loss infinite. Each is declared in `EXCLUSIONS` in
`src/data/prepare_dataset.py` with its measured numbers. **Five of them are not
text lines at all** - they are taller than they are wide, so they are block or
page crops that slipped into the release:

| image | original | width at h=64 | frames | label needs |
| --- | --- | --- | --- | --- |
| 031_001_0.jpg | 656x1228 | 34 | 8 | 11 |
| 030_001_2.jpg | 516x781 | 42 | 10 | 18 |
| 011_005_0.jpg | 1289x817 | 101 | 25 | 32 |
| 025_010_13.jpg | 839x562 | 96 | 24 | 34 |
| 009_003_0.jpg | 251x195 | 82 | 20 | 21 |
| 043_015_13.jpg | 1749x354 | 316 | 79 | 89 |
| 043_019_0.jpg | 1728x308 | 359 | 89 | 96 |
| 043_019_3.jpg | 1748x288 | 388 | 97 | 105 |
| 125_023_18.jpg | 1784x173 | 660 | 165 | 182 |
| 028_009_14.jpg | 1893x161 | 752 | 188 | 196 |

**None is in the test split**, so the reported test figure is over the full
official 2,096 lines. These counts and exclusions must appear in every results
table.

Note for the VLM: the exclusions exist because of the **CRNN's** CTC frame
arithmetic, but the VLM reads the same manifests anyway - the two models must see
identical examples, and 10 records out of 8,079 cannot carry a comparison.

### Pixel statistics

Measured over the 8,069 training images only, after resizing to height 64
(278,862,208 pixels):

| | value |
| --- | --- |
| mean | **0.570364** |
| std | **0.195030** |
| background (modal pixel) | **0.714** (182/255) |

These are scans of **old printed books, on grey paper**. Only 4.3% of pixels are
brighter than 200/255 and the median is 154. Statistics from a white-paper corpus
would shift every input by roughly two standard deviations, and padding with
white would paste bright blocks onto grey pages. Both values are set explicitly
in `configs/crnn_printed.yaml`. (These statistics standardise the CRNN's input;
the VLM uses its own processor's preprocessing, which is part of the model.)

### Vocabulary

**151 characters, 152 CTC outputs**, built from the training split only.
0 characters appear only in val or test, so there is no vocabulary-induced CER
floor.

### Known limitations to report

- Real scans of old books, so print degradation, bleed-through and uneven
  lighting are present. This is a strength for realism and a difficulty for the
  model.
- 30 transcriptions appear in both train and test. They are mostly bare numerals
  and are reported, not removed.
- Non-commercial licence: trained weights and adapters inherit CC BY-NC-SA
  obligations.
- The reported CER is an in-domain figure; out-of-domain photographs degrade it
  badly (evidence in `reports/experiment_log.md`, 2026-11-15, measured on the
  handwritten model then in scope - the same caveat class applies here).

### UTRSet-Synth - downloaded, not used

`UTRSet-Synth.zip`, **197,028,289 bytes**, MD5 `8708673cfb8bf67dfeb9baf62fbe45ae`,
20,000 synthetic line images with `labels.txt` (name and label separated by a
space). It is **deliberately not used**: adding it to the CRNN's training data
while the VLM did not get it would make the comparison measure training data
rather than the models. If it is ever used, both models must get it.

---

## Unicode normalization - decided, with measured evidence

**The decision (unchanged since 2026-11):** `normalize_for_eval` applies NFKC,
removes invisible formatting characters, folds Arabic letter variants to their
Urdu forms, and collapses whitespace. Diacritics are kept. Digits are NOT folded.
Genuine Urdu letters (آ ؤ ئ ھ ے) are NOT folded. Manifests keep `text_raw`
beside `text_normalized`, and every run reports the normalized (primary) and raw
(stricter secondary) scores.

The decision was originally made on measurements over the NUST-UHWR
transcriptions (in git history). Re-measured **on UTRSet-Real** on 2026-12-08
(all 11,151 manifest records, `text_raw`, script run against the committed
manifests):

| finding | value |
| --- | --- |
| raw labels changed by NFKC alone | 101 |
| Arabic Presentation Forms (U+FB50-FDFF, U+FE70-FEFF) | **none** |
| U+0647 ARABIC HEH (ه; Urdu prefers ہ U+06C1) | 498 |
| U+064A ARABIC YEH (ي; Urdu prefers ی U+06CC) | 318 |
| U+0624 WAW WITH HAMZA ABOVE (ؤ) | 228 |
| U+0629 TEH MARBUTA (ة) | 117 |
| U+0623 ALEF WITH HAMZA ABOVE (أ) | 99 |

What this means for the comparison:

- Unlike the handwritten corpus, the printed ground truth contains **no
  presentation-form ligatures**, so NFKC's ligature expansion is idle here -
  but it still protects against a generative model *emitting* a presentation
  form (e.g. ﷲ) and being scored wrong for it.
- The **Arabic letter variants are common** (~1,260 occurrences). A generative
  VLM will often emit the visually identical Urdu-preferred code point (ہ, ی)
  where the ground truth has the Arabic one. Without the shared variant folding
  it would be penalised for output a human cannot distinguish from correct,
  while the CRNN - which predicts only vocabulary indices learned from these
  same labels - cannot make that error class. **Shared normalization is a
  fairness requirement, not a cosmetic choice.**

Normalized and raw CER agreed to four decimals for the CRNN (2026-11-28), so the
normalization is not carrying the CRNN's result.

---

## Checks still to run

1. Near-duplicate (not byte-identical) image detection across splits.
   Exact-hash duplication has been checked (0 across train/test); perceptual
   near-duplicate detection is more expensive and is deferred until needed.
2. If the VLM's output cleaning rule changes, re-verify on validation that raw
   and normalized scores still move together.
