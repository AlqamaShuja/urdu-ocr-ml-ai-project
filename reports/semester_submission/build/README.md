# Build scripts for the semester-submission documents

The two `.docx` files one level up are generated, not hand-written. Edit the
scripts here and rebuild instead of editing the Word files directly, so the
reference numbering stays consistent.

The course portal has two upload slots, so there are two files. The Introduction
is **Section 1 of the Project Report**, not a separate document (a standalone
`Introduction.docx` existed on 2026-11-29 and was folded in on 2026-11-30).

| File | Produces |
| --- | --- |
| `report.js` | `Project_Report.docx` (Introduction, Background, Methodology, Experiments/Results, Comparison, Conclusion; covers the CRNN work done so far). Embeds two example line images from `data/raw/`, so it needs the datasets on disk and the repository root as its second argument |
| `litreview.js` | `Literature_Review.docx` |
| `references.js` | the single reference database; keys are cited in the text as `{key}` and numbered in order of first appearance (IEEE style); every entry carries a DOI or URL |
| `common.js` | page setup (A4, 1-inch margins, Times New Roman 12 pt, 1.5 spacing), headings, tables, lists, reference list |
| `plot_printed_curves.py` | draws `fig_printed_training_curves.png` (Figure 2 of the report) from `outputs/metrics/crnn_printed_train_log_from_notebook.csv`; needs matplotlib |
| `to_pdf.ps1` | converts a `.docx` to PDF through Microsoft Word, for checking |
| `render.py` | renders PDF pages to PNG with PyMuPDF, for checking |

## Rebuild

Needs Node.js, the `docx` npm package, and Python (used only to strip folder
entries from the ZIP, which some upload services reject).

```bat
cd reports\semester_submission\build
npm install docx@9.5.1 --no-save
node report.js ..\Project_Report.docx ..\..\..
node litreview.js ..\Literature_Review.docx
powershell -File to_pdf.ps1 ..\Project_Report.docx
```

Do not commit `node_modules/` or `package-lock.json` from this folder.

## Rules that apply to the text

- Every number must come from `reports/experiment_log.md` or
  `reports/dataset_card.md`. Do not type a result that was not measured.
- Every reference must be verified (publisher page, arXiv abstract, OpenAlex or
  the Zenodo API) before it is added to `references.js`.
- The VLM is "next phase" until something is actually run.
- The documents are standalone submissions, not thesis chapters: no "Chapter N"
  labels, section numbers start at 1 in each file.
