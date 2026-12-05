"""
ocr_parser.py  (v4 — FAST Production)
----------------------------------------------
FAST ingestion pipeline. NO ML models during upload.

Text pipeline:  PyMuPDF native → Tesseract OCR (scanned pages only)
Image pipeline: Save image → CLIP embedding later (NO BLIP, NO Qwen)
Vision:         ON-DEMAND only at query time via /ask endpoint

Image filtering: skip blank/logo/icon images (size + variance check).
"""

import logging
import os
import uuid
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

PAGE_IMAGE_DIR  = os.getenv("PAGE_IMAGE_DIR",  "./data/page_images")
EMBED_IMAGE_DIR = os.getenv("EMBED_IMAGE_DIR", "./data/embedded_images")

# Image quality thresholds — skip images that are icons/logos/blank
MIN_IMAGE_WIDTH  = 120   # pixels
MIN_IMAGE_HEIGHT = 120   # pixels
MIN_VARIANCE     = 80    # pixel variance — below this = blank/solid colour


def _ensure_dirs(doc_id: str):
    Path(PAGE_IMAGE_DIR).mkdir(parents=True, exist_ok=True)
    Path(EMBED_IMAGE_DIR).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(PAGE_IMAGE_DIR,  doc_id)).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(EMBED_IMAGE_DIR, doc_id)).mkdir(parents=True, exist_ok=True)


def _is_meaningful_image(img_bytes: bytes, width: int, height: int) -> bool:
    """Filter out blank, solid-colour, and tiny images using pixel variance and entropy."""
    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        return False
    try:
        import io, numpy as np
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes)).convert("L")   # grayscale
        arr = np.array(img)
        
        # 1. Variance check
        variance = float(arr.var())
        if variance < MIN_VARIANCE:
            logger.debug(f"Skipping low-variance image ({variance:.1f} < {MIN_VARIANCE})")
            return False
            
        # 2. Entropy / Color richness check
        # Real textbook diagrams have anti-aliasing, shading, and text (hundreds of colors)
        # Vector masks, bullet points, and background artifacts usually have < 10 exact pixel values.
        unique_colors = len(np.unique(arr))
        if unique_colors < 15:
            logger.debug(f"Skipping low-entropy artifact (Colors: {unique_colors})")
            return False
            
        return True
    except Exception:
        return width >= MIN_IMAGE_WIDTH and height >= MIN_IMAGE_HEIGHT


def _render_page_to_image(fitz_page, doc_id: str, page_num: int) -> str:
    """Render PDF page to PNG for the viewer. Returns relative path."""
    import fitz
    mat = fitz.Matrix(2.0, 2.0)
    pix = fitz_page.get_pixmap(matrix=mat, alpha=False)
    rel_path = f"{doc_id}/page_{page_num:04d}.png"
    pix.save(os.path.join(PAGE_IMAGE_DIR, rel_path))
    return rel_path


def _extract_text_from_page(fitz_page) -> tuple:
    """
    Extract text from a page. Returns (text: str, used_ocr: bool).
    Tries native PyMuPDF first (fast), then Tesseract for scanned pages.
    """
    text = fitz_page.get_text("text").strip()
    if len(text) >= 50:
        return text, False

    # Scanned page — use Tesseract
    try:
        import fitz as _fitz, io
        from PIL import Image
        mat = _fitz.Matrix(2.0, 2.0)
        pix = fitz_page.get_pixmap(matrix=mat, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        import pytesseract
        ocr = pytesseract.image_to_string(img, lang="eng").strip()
        if ocr:
            return ocr, True
    except Exception as e:
        logger.debug(f"Tesseract unavailable: {e}")

    return text, False


def _extract_tables_safe(pdf_path: str, page_idx: int) -> List[str]:
    """Extract tables using pdfplumber. Never crashes pipeline."""
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            if page_idx >= len(pdf.pages):
                return []
            page = pdf.pages[page_idx]
            tables = page.extract_tables() or []
            result = []
            for tbl in tables:
                if not tbl:
                    continue
                rows = []
                for i, row in enumerate(tbl):
                    clean = [str(c or "").strip().replace("\n", " ") for c in row]
                    rows.append("| " + " | ".join(clean) + " |")
                    if i == 0:
                        rows.append("|" + "|".join(["---"] * len(clean)) + "|")
                if rows:
                    result.append("\n".join(rows))
            return result
    except Exception as e:
        logger.debug(f"Table extraction failed on page {page_idx}: {e}")
        return []


def _extract_embedded_images_fast(fitz_page, fitz_doc, doc_id: str,
                                   page_num: int) -> List[Dict]:
    """
    Extract embedded images. NO ML models — just save + metadata.
    Qwen2-VL analysis happens ON-DEMAND at query time.
    Filters: blank images, logos, icons (size + variance).
    """
    images = []
    try:
        import io
        from PIL import Image
        img_list = fitz_page.get_images(full=True)

        for img_idx, img_info in enumerate(img_list[:15]):
            try:
                xref = img_info[0]
                base = fitz_doc.extract_image(xref)
                img_bytes = base["image"]
                img_ext   = base.get("ext", "png")

                # Quick decode for dimensions
                img = Image.open(io.BytesIO(img_bytes))
                w, h = img.size

                # Filter: skip tiny/blank images
                if not _is_meaningful_image(img_bytes, w, h):
                    continue

                rel_path = f"{doc_id}/page_{page_num:04d}_img{img_idx:02d}.{img_ext}"
                out_path  = os.path.join(EMBED_IMAGE_DIR, rel_path)
                with open(out_path, "wb") as f:
                    f.write(img_bytes)

                # Nearby text for context (fast, no model)
                nearby_text = ""
                try:
                    import fitz as _fitz
                    rect = fitz_page.get_image_rects(xref)
                    if rect:
                        r = rect[0]
                        below = fitz_page.get_text("text", clip=_fitz.Rect(
                            r.x0, r.y1, r.x1, r.y1 + 60)).strip()
                        above = fitz_page.get_text("text", clip=_fitz.Rect(
                            r.x0, max(0, r.y0 - 40), r.x1, r.y0)).strip()
                        nearby_text = " | ".join(t for t in [below, above] if t)
                except Exception:
                    pass

                # Figure label detection (pure regex, fast)
                from ingestion.image_captioner import detect_figure_label
                figure_label = detect_figure_label(nearby_text)

                caption = nearby_text or f"Image on page {page_num}"

                images.append({
                    "image_path":   rel_path,
                    "image_type":   "embedded",
                    "caption":      caption,
                    "ocr_text":     "",
                    "figure_label": figure_label,
                    "bbox":         None,
                    "width":        w,
                    "height":       h,
                    # Vision analysis deferred to query time
                    "qwen_caption": None,
                })

            except Exception:
                continue

    except Exception as e:
        logger.debug(f"Image extraction error page {page_num}: {e}")

    return images


def parse_pdf(pdf_path: str, doc_id: Optional[str] = None) -> List[Dict]:
    """
    Parse a PDF. FAST: text + tables + save images. Zero ML during ingestion.
    """
    import fitz
    doc_id = doc_id or str(uuid.uuid4())
    _ensure_dirs(doc_id)

    logger.info(f"[OCR] Starting fast parse: {os.path.basename(pdf_path)} | doc={doc_id}")

    with fitz.open(pdf_path) as fitz_doc:
        total_pages = len(fitz_doc)
        logger.info(f"[OCR] {total_pages} pages to process")
        pages = []

        for page_idx in range(total_pages):
            page_num  = page_idx + 1
            fitz_page = fitz_doc[page_idx]

            try:
                # 1. Render page PNG (for viewer)
                try:
                    page_image_path = _render_page_to_image(fitz_page, doc_id, page_num)
                except Exception as e:
                    logger.warning(f"[OCR] Page {page_num} render failed: {e}")
                    page_image_path = ""

                # 2. Extract text
                text, has_ocr = _extract_text_from_page(fitz_page)

                # 3. Extract tables
                tables = _extract_tables_safe(pdf_path, page_idx)

                # 4. Extract images (fast, no ML)
                try:
                    embedded_images = _extract_embedded_images_fast(
                        fitz_page, fitz_doc, doc_id, page_num)
                except Exception as e:
                    logger.debug(f"[OCR] Image extract error p{page_num}: {e}")
                    embedded_images = []

                pages.append({
                    "page_number":    page_num,
                    "text":           text,
                    "tables":         tables,
                    "page_image_path": page_image_path,
                    "embedded_images": embedded_images,
                    "has_ocr":        has_ocr,
                    "has_tables":     bool(tables),
                    "has_images":     bool(embedded_images),
                    "layout_blocks":  [],
                })

            except Exception as e:
                logger.error(f"[OCR] Page {page_num} FAILED: {e}")
                pages.append({
                    "page_number": page_num, "text": "", "tables": [],
                    "page_image_path": "", "embedded_images": [],
                    "has_ocr": False, "has_tables": False, "has_images": False,
                    "layout_blocks": [],
                })

            # Progress log every 10 pages
            if page_num % 10 == 0 or page_num == total_pages:
                text_len = len(pages[-1].get("text", ""))
                logger.info(f"[OCR] {page_num}/{total_pages} | "
                            f"text={text_len}c tables={len(pages[-1].get('tables',[]))} "
                            f"imgs={len(pages[-1].get('embedded_images',[]))}")

    logger.info(f"[OCR] COMPLETE: {len(pages)} pages in {os.path.basename(pdf_path)}")
    return pages


def parse_image_file(image_path: str, doc_id: Optional[str] = None) -> List[Dict]:
    """Parse a single image file as a one-page document."""
    from PIL import Image
    doc_id = doc_id or str(uuid.uuid4())
    _ensure_dirs(doc_id)

    rel_path = f"{doc_id}/page_0001.png"
    out_path  = os.path.join(PAGE_IMAGE_DIR, rel_path)
    Image.open(image_path).convert("RGB").save(out_path)

    text = ""
    try:
        import pytesseract
        text = pytesseract.image_to_string(Image.open(out_path), lang="eng").strip()
    except Exception:
        pass

    return [{
        "page_number": 1, "text": text, "tables": [],
        "page_image_path": rel_path, "embedded_images": [],
        "has_ocr": True, "has_tables": False, "has_images": False, "layout_blocks": [],
    }]


# Legacy compat
def parse_pdf_page_range(pdf_path: str, doc_id: str,
                          start_page: int, end_page: int) -> List[Dict]:
    all_pages = parse_pdf(pdf_path, doc_id=doc_id)
    return [p for p in all_pages if start_page <= p["page_number"] <= end_page]
