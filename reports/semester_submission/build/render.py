"""Render every page of the given PDFs to PNG (70 dpi) into ../pages/."""
import sys, pathlib, pymupdf

out = pathlib.Path(__file__).parent.parent / "pages"
out.mkdir(exist_ok=True)
for old in out.glob("*.png"):
    old.unlink()
for pdf in sys.argv[1:]:
    doc = pymupdf.open(pdf)
    stem = pathlib.Path(pdf).stem
    for i, page in enumerate(doc):
        page.get_pixmap(dpi=70).save(out / f"{stem}-{i + 1:02d}.png")
    print(stem, len(doc), "pages rendered")
