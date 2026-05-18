"""
chunker.py  (v3 — Semantic Metadata)
---------------------------------------
Creates 4 chunk types with RICH semantic metadata:
  1. TEXT   — hierarchical, section-aware segments
  2. TABLE  — full markdown + extracted headers + title + keywords
  3. PAGE_IMAGE  — full page render + aggregated context
  4. EMBEDDED_IMAGE — per-figure with label, type, section, keywords

NO ML models used here — all metadata is extracted via fast heuristics.
"""

import logging
import re
import uuid
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

MAX_CHUNK_CHARS = 1200
MIN_CHUNK_CHARS = 80
OVERLAP_CHARS   = 120

# ─── Diagram type classifier (pure keywords, zero ML) ─────────────────────────
_DIAGRAM_KEYWORDS = {
    "er diagram":        ["entity", "relationship", "er diagram", "erd", "cardinality",
                          "foreign key", "primary key", "schema", "attribute"],
    "flowchart":         ["flowchart", "flow chart", "flow diagram", "process flow",
                          "decision", "start", "end", "step", "arrow"],
    "architecture":      ["architecture", "system design", "component", "module",
                          "layer", "tier", "microservice", "service", "api gateway"],
    "uml":               ["uml", "class diagram", "sequence diagram", "use case",
                          "object diagram", "activity diagram", "state diagram"],
    "dfd":               ["dfd", "data flow", "data flow diagram", "process", "store",
                          "external entity", "dataflow"],
    "network":           ["network", "topology", "router", "switch", "node",
                          "server", "client", "subnet", "protocol"],
    "bar chart":         ["bar chart", "bar graph", "histogram", "frequency"],
    "pie chart":         ["pie chart", "pie graph", "percentage", "proportion"],
    "line graph":        ["line graph", "line chart", "trend", "time series"],
}


def _classify_diagram(text: str, caption: str = "") -> str:
    """Heuristic diagram type classifier. Returns type string or 'figure'."""
    combined = (text + " " + caption).lower()
    for dtype, keywords in _DIAGRAM_KEYWORDS.items():
        if any(k in combined for k in keywords):
            return dtype
    return "figure"


def _extract_table_headers(table_md: str) -> str:
    """Parse first row of a markdown table as the header string."""
    lines = [l.strip() for l in table_md.strip().splitlines() if l.strip()]
    if not lines:
        return ""
    # First line is the header row: | Col1 | Col2 | Col3 |
    header_line = lines[0]
    cells = [c.strip() for c in header_line.strip("|").split("|") if c.strip()]
    return ", ".join(cells)


def _extract_table_title(page_text: str, table_md: str) -> str:
    """
    Look for the nearest heading or 'Table X:' label in the page text
    that appears before the table content.
    """
    # Find first data cell in table to locate in text
    lines = table_md.strip().splitlines()
    first_data = ""
    for line in lines:
        cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
        if cells and cells[0] not in ("---", "==="):
            first_data = cells[0]
            break

    # Search for table label "Table N:" anywhere in page
    m = re.search(r'(Table\s+\d+[\.:][^\n]{0,80})', page_text, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # Look for a short bold or heading-like line near the table
    if first_data:
        idx = page_text.lower().find(first_data.lower())
        if idx > 0:
            before = page_text[max(0, idx - 200):idx]
            short_lines = [l.strip() for l in before.splitlines()
                           if 3 <= len(l.strip()) <= 80 and not l.strip().endswith(".")]
            if short_lines:
                return short_lines[-1]

    return ""


def _extract_section_heading(page_text: str, position_hint: str = "") -> str:
    """Find the most likely section heading in a page of text."""
    # Look for lines that look like headings (short, no period at end, possibly numbered)
    heading_pattern = re.compile(
        r'^(\d+[\.\d]*\s+[A-Z][^\n]{3,60}|[A-Z][A-Z\s]{2,50})$', re.MULTILINE
    )
    headings = heading_pattern.findall(page_text)
    if headings:
        return headings[0].strip()

    # Fallback: first short line
    lines = [l.strip() for l in page_text.splitlines()
             if 3 <= len(l.strip()) <= 80 and not l.strip().endswith(".")]
    return lines[0] if lines else ""


def _extract_keywords_from_text(text: str, max_kw: int = 10) -> str:
    """Extract meaningful keywords from text using term frequency (no ML)."""
    # Remove markdown table syntax
    clean = re.sub(r'[|\-#\[\]]', ' ', text.lower())
    # Remove stop words
    stops = {
        "the","a","an","is","in","on","of","to","and","or","for","with","this",
        "that","from","are","was","were","be","been","by","at","it","its","as",
        "also","can","has","have","which","when","will","not","but","all","more",
        "table","page","figure","image","diagram",
    }
    words = re.findall(r'[a-z][a-z0-9]{2,}', clean)
    freq = {}
    for w in words:
        if w not in stops:
            freq[w] = freq.get(w, 0) + 1
    top = sorted(freq, key=lambda k: freq[k], reverse=True)[:max_kw]
    return " ".join(top)


def _split_text(text: str) -> List[str]:
    """Split text into semantic paragraph-based chunks."""
    if not text.strip():
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > MIN_CHUNK_CHARS]
    if not paragraphs:
        return [text.strip()] if text.strip() else []

    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) <= MAX_CHUNK_CHARS:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > MAX_CHUNK_CHARS:
                sentences = para.replace(". ", ".|").split("|")
                buf = ""
                for s in sentences:
                    if len(buf) + len(s) <= MAX_CHUNK_CHARS:
                        buf += " " + s
                    else:
                        if buf.strip():
                            chunks.append(buf.strip())
                        buf = s
                current = buf.strip()
            else:
                current = para
    if current:
        chunks.append(current)
    return chunks


def _extract_title(text: str) -> str:
    """Detect a section title from the first line of a text chunk."""
    lines = text.strip().split("\n")
    first = lines[0].strip()
    if 3 <= len(first) <= 80 and not first.endswith("."):
        return first
    return ""


def chunk_pages(pages: List[Dict],
                doc_id: str,
                user_id: str = "default_user") -> List[Dict]:
    """
    Convert parsed pages → multi-type chunks with FULL semantic metadata.

    Each chunk has: id, doc_id, user_id, page_number, chunk_type,
    text (embedding-ready), image_path, caption, section_title,
    keywords, diagram_type (figures), table_headers, table_title (tables).
    """
    all_chunks  = []
    table_count = 0
    image_count = 0
    text_count  = 0

    for page in pages:
        page_num   = page["page_number"]
        page_text  = page.get("text", "").strip()
        section_hd = _extract_section_heading(page_text)

        # ── 1. TEXT CHUNKS ───────────────────────────────────────────────────
        for seg in _split_text(page_text):
            if len(seg) < MIN_CHUNK_CHARS:
                continue
            sec_title = _extract_title(seg) or section_hd
            keywords  = _extract_keywords_from_text(seg, 8)
            all_chunks.append({
                "id":             str(uuid.uuid4()),
                "doc_id":         doc_id,
                "user_id":        user_id,
                "page_number":    page_num,
                "chunk_type":     "text",
                "text":           seg,
                "image_path":     None,
                "caption":        None,
                "section_title":  sec_title,
                "keywords":       keywords,
                "table_headers":  "",
                "table_title":    "",
                "diagram_type":   "",
                "figure_label":   "",
            })
            text_count += 1

        # ── 2. TABLE CHUNKS ──────────────────────────────────────────────────
        for tbl_idx, table_md in enumerate(page.get("tables", [])):
            if not table_md.strip():
                continue

            headers     = _extract_table_headers(table_md)
            tbl_title   = _extract_table_title(page_text, table_md)
            keywords    = _extract_keywords_from_text(headers + " " + page_text[:400], 8)

            # Build rich searchable text — title first so embedding hits on it
            parts = [f"[TABLE — Page {page_num}]"]
            if tbl_title:
                parts.append(f"Title: {tbl_title}")
            if headers:
                parts.append(f"Columns: {headers}")
            parts.append(table_md)

            table_text = "\n".join(parts)

            all_chunks.append({
                "id":            str(uuid.uuid4()),
                "doc_id":        doc_id,
                "user_id":       user_id,
                "page_number":   page_num,
                "chunk_type":    "table",
                "text":          table_text,
                "image_path":    None,
                "caption":       tbl_title or f"Table on page {page_num}",
                "section_title": tbl_title or section_hd or f"Table {tbl_idx+1} (Page {page_num})",
                "keywords":      keywords,
                "table_headers": headers,
                "table_title":   tbl_title,
                "diagram_type":  "",
                "figure_label":  "",
            })
            table_count += 1

        # ── 3. PAGE IMAGE CHUNK (full-page render) ───────────────────────────
        page_img = page.get("page_image_path")
        if page_img:
            parts = [f"[PAGE IMAGE — Page {page_num}]"]
            if section_hd:
                parts.append(f"Section: {section_hd}")
            if page_text:
                parts.append(page_text[:1500])
            for tbl in page.get("tables", []):
                h = _extract_table_headers(tbl)
                if h:
                    parts.append(f"[Table columns on this page]: {h}")
            for emb in page.get("embedded_images", []):
                cap = emb.get("caption", "")
                fl  = emb.get("figure_label", "")
                if fl or cap:
                    parts.append(f"[Figure on this page]: {fl} {cap}".strip())

            image_desc = "\n".join(parts)
            keywords   = _extract_keywords_from_text(page_text[:500], 8)

            all_chunks.append({
                "id":            str(uuid.uuid4()),
                "doc_id":        doc_id,
                "user_id":       user_id,
                "page_number":   page_num,
                "chunk_type":    "page_image",
                "text":          image_desc,
                "image_path":    page_img,
                "caption":       f"Full page {page_num}" + (f" — {section_hd}" if section_hd else ""),
                "section_title": section_hd or f"Page {page_num}",
                "keywords":      keywords,
                "table_headers": "",
                "table_title":   "",
                "diagram_type":  "",
                "figure_label":  "",
            })
            image_count += 1

        # ── 4. EMBEDDED IMAGE CHUNKS (per-figure) ────────────────────────────
        for emb_img in page.get("embedded_images", []):
            caption     = emb_img.get("caption", "") or f"Figure on page {page_num}"
            ocr_text    = emb_img.get("ocr_text", "") or ""
            figure_label = emb_img.get("figure_label") or ""
            bbox        = emb_img.get("bbox")

            # Classify the diagram type semantically
            diagram_type = _classify_diagram(caption + " " + page_text[:300], caption)

            # Build rich searchable text
            parts = [f"[FIGURE — Page {page_num}]"]
            if figure_label:
                parts.append(f"Label: {figure_label.replace('_', ' ')}")
            parts.append(f"Type: {diagram_type}")
            if section_hd:
                parts.append(f"Section: {section_hd}")
            parts.append(f"Caption: {caption}")
            if ocr_text and len(ocr_text) > 10:
                parts.append(f"Text in figure: {ocr_text[:400]}")

            img_text = "\n".join(parts)
            keywords = _extract_keywords_from_text(
                caption + " " + section_hd + " " + page_text[:300], 10
            )

            all_chunks.append({
                "id":            str(uuid.uuid4()),
                "doc_id":        doc_id,
                "user_id":       user_id,
                "page_number":   page_num,
                "chunk_type":    "embedded_image",
                "text":          img_text,
                "image_path":    emb_img["image_path"],
                "caption":       caption,
                "section_title": section_hd or f"Figure (Page {page_num})",
                "keywords":      keywords,
                "table_headers": "",
                "table_title":   "",
                "diagram_type":  diagram_type,
                "figure_label":  figure_label,
                "gemini_caption": "",
                "bbox":          bbox,
            })
            image_count += 1

    logger.info(
        f"Created {len(all_chunks)} chunks for doc {doc_id} "
        f"({table_count} tables, {text_count} text, {image_count} images)"
    )
    return all_chunks
