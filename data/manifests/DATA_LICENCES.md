# Licences for the data redistributed in this folder

The CSV files here are **derived from two third-party datasets**. They contain
each dataset's ground-truth transcriptions, so committing them to a public
repository redistributes a substantial part of those datasets. The terms below
are therefore not a formality - they are the terms this folder is published
under.

The image files themselves are **not** in this repository: `data/raw/` is
gitignored. Only paths, transcriptions and measured dimensions are here.

---

## nust_uhwr_*.csv - NUST-UHWR (handwritten)

- **Source:** Zenodo record [21674269](https://zenodo.org/records/21674269)
- **Licence:** **CC BY 4.0**
- **Obligation:** attribution. No restriction on commercial use or on the
  licence of derivative works.

---

## utrset_real_*.csv - UTRSet-Real (printed)

- **Source:** the UTRNet project,
  <https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition>
- **Licence:** **CC BY-NC-SA 4.0** — "for Noncommercial (academic & research)
  purposes only", as stated in that repository's README.
- **Citation required:**

  > Abdur Rahman, Arjun Ghosh, Chetan Arora. *UTRNet: High-Resolution Urdu Text
  > Recognition In Printed Documents.* 17th International Conference on Document
  > Analysis and Recognition (ICDAR), 2023. <https://arxiv.org/abs/2306.15782>

**The three obligations, and how they are met here:**

| | |
| --- | --- |
| **BY** — attribution | the citation above, repeated in `reports/dataset_card.md` and in the thesis |
| **NC** — non-commercial | this is Master's thesis research; the data and anything trained on it must not be used commercially |
| **SA** — share-alike | **`utrset_real_*.csv` and `utrset_real_vocab.json` in this folder are published under CC BY-NC-SA 4.0**, the same licence as the dataset they derive from |

**This reaches further than these files.** Any model trained on UTRSet-Real is an
adapted work. If `crnn_printed_best.pt` is ever published, released or shared, it
carries the same CC BY-NC-SA 4.0 obligations: attribution, non-commercial, and
the same licence onward.

---

## What this says about the rest of the repository

The project's own code and documentation are not covered by either licence
above, and the repository currently declares no licence of its own, which under
GitHub's terms means "all rights reserved" by default. If a licence is added for
the project, it must not contradict the CC BY-NC-SA 4.0 terms attached to the
UTRSet-Real derivatives in this folder.
