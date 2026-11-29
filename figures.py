"""A1 (L2.1): extract figures from the course PDFs, keeping document and page."""
import hashlib
import json
import random
import sys
from pathlib import Path

import pymupdf as fitz

BASE = Path(__file__).parent
PDF_DIR = BASE / "data" / "pdfs"
FIG_DIR = BASE / "data" / "figures"
JSON_PATH = FIG_DIR / "figures.json"

MIN_W = 150        # minimum width in pixels
MIN_H = 150        # minimum height in pixels
MAX_RATIO = 6.0    # drop very long thin strips (banners, separators)
KEEP_EXT = {"png", "jpg", "jpeg"}


def _save(doc, xref, info, out_base):
    """Save one image. Convert to PNG when the format is unusual or has a mask."""
    ext = info["ext"].lower()
    smask = info.get("smask", 0)
    if ext in KEEP_EXT and not smask:
        path = out_base.with_suffix("." + ext)
        path.write_bytes(info["image"])
        return path
    pix = fitz.Pixmap(doc, xref)
    if pix.n - pix.alpha >= 4:                 # CMYK -> RGB
        pix = fitz.Pixmap(fitz.csRGB, pix)
    if smask and not pix.alpha:                # re-apply transparency
        pix = fitz.Pixmap(pix, fitz.Pixmap(doc, smask))
    path = out_base.with_suffix(".png")
    pix.save(str(path))
    return path


def extract_all():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.iterdir():                # start from scratch
        if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".json"}:
            f.unlink()

    records = []
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        name = pdf_path.stem
        doc = fitz.open(pdf_path)
        seen_xref, seen_hash = set(), set()
        for page_index in range(len(doc)):
            page = doc[page_index]
            n = 0
            for img in page.get_images(full=True):
                xref = img[0]
                if xref in seen_xref:
                    continue
                seen_xref.add(xref)
                try:
                    info = doc.extract_image(xref)
                except Exception:
                    continue
                if not info:
                    continue
                w, h = info["width"], info["height"]
                if w < MIN_W or h < MIN_H:
                    continue
                if max(w / h, h / w) > MAX_RATIO:
                    continue
                digest = hashlib.md5(info["image"]).hexdigest()
                if digest in seen_hash:
                    continue
                seen_hash.add(digest)

                n += 1
                rects = page.get_image_rects(xref)
                bbox = [round(v, 1) for v in rects[0]] if rects else None
                fig_id = f"{name}_p{page_index + 1}_{n}"
                path = _save(doc, xref, info, FIG_DIR / fig_id)
                records.append({
                    "id": fig_id,
                    "file": f"data/figures/{path.name}",
                    "document": name,
                    "page": page_index + 1,
                    "width": w,
                    "height": h,
                    "bbox": bbox,
                })
        doc.close()

    JSON_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{len(records)} figures saved in {FIG_DIR}")
    counts = {}
    for r in records:
        counts[r["document"]] = counts.get(r["document"], 0) + 1
    for doc_name in sorted(counts):
        print(f"  {doc_name}: {counts[doc_name]}")
    return records


def sample(k=10):
    records = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    for r in random.sample(records, min(k, len(records))):
        print(f"{r['id']:<28} {r['document']}.pdf  page {r['page']}  {r['width']}x{r['height']}  {r['file']}")


if __name__ == "__main__":
    if "--sample" in sys.argv:
        sample()
    else:
        extract_all()