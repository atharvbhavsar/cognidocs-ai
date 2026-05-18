import logging
import fitz
import re
from collections import Counter
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

# ─── OCR Quality Filters ─────────────────────────────────────────────────────

# Patterns that clearly signal garbage OCR fragments
_OCR_GARBAGE_PATTERNS = re.compile(
    r"""
    ^[^a-zA-Z0-9]+$                   # only punctuation/symbols
    | ^\d+$                            # pure numbers
    | ^[A-Z]{1,3}$                    # single-letter / 2-3 char all-caps fragments (like "A", "DB")
    | ^[a-z]{1,3}$                    # tiny lowercase fragment (like "as", "in", "of")
    | .*[\x00-\x08\x0b-\x1f\x7f].*   # control characters
    """,
    re.VERBOSE,
)

# Words that are structural/layout noise, not educational concepts
_STRUCTURAL_NOISE = {
    "page", "fig", "figure", "table", "ref", "references", "bibliography",
    "appendix", "index", "copyright", "www", "http", "https", "doi",
    "email", "tel", "fax", "isbn", "department", "university", "college",
    "professor", "dr", "mr", "ms", "cont", "contd", "pg", "pp",
    "slide", "slides", "ppt", "lecture", "notes", "note",
}

# Minimum meaningful word length for a concept word
_MIN_WORD_LEN = 2

# ─── Concept Validation ───────────────────────────────────────────────────────

def _is_clean_concept(text: str) -> bool:
    """
    Returns True ONLY if `text` is a real, clean educational concept.
    Filters out OCR artifacts, broken words, structural noise, and garbage.
    """
    text = text.strip()

    # Length guard
    if len(text) < 3 or len(text) > 90:
        return False

    # Must have at least one letter
    if not re.search(r'[a-zA-Z]', text):
        return False

    # STRICT FILTERING: Reject structural hierarchy labels
    # e.g., "UNIT-1", "UNIT II", "CHAPTER 1", "INDEX", "SYLLABUS", "OBJECTIVES"
    lower_text = text.lower()
    if re.match(r'^(unit|chapter|module|section|part|page)\s*[-_:]?\s*[0-9a-zivx]+$', lower_text):
        return False
        
    exact_rejects = {"index", "references", "syllabus", "objectives", "textbooks", "bibliography", "appendix", "urls"}
    if lower_text in exact_rejects:
        return False

    # Reject obvious garbage patterns
    if _OCR_GARBAGE_PATTERNS.match(text):
        return False

    # Reject fragments that START with lowercase (mid-word OCR splits: "pare a", "schema as")
    if text[0].islower():
        return False

    words = text.split()

    # Too many words → probably a sentence, not a concept
    if len(words) > 9:
        return False

    # Check each individual word
    for word in words:
        clean = re.sub(r'[^a-zA-Z0-9]', '', word)
        if len(clean) == 0:
            continue

        # Very short fragments that aren't known abbreviations
        if len(clean) < _MIN_WORD_LEN:
            return False

        # Detect broken ALL-CAPS fragments: starts mid-word (no vowel in short cap)
        # e.g. "YSTEM", "ANAGEMENT" → these are broken OCR
        if word.isupper() and len(word) <= 5 and len(word) >= 2:
            vowels = sum(1 for c in word.lower() if c in 'aeiou')
            # Real acronyms like "DBMS", "SQL" have no vowel requirement
            # but fragments like "YSTEM" have vowels at non-start positions
            if word not in ('DBMS', 'SQL', 'DDL', 'DML', 'DCL', 'TCL',
                            'ER', 'EER', 'RDBMS', 'NoSQL', 'ACID', 'OLAP',
                            'OLTP', 'XML', 'JSON', 'CSV', 'API', 'URL', 'OS',
                            'CPU', 'RAM', 'I/O', 'AI', 'ML', 'DL', 'NLP'):
                # If it doesn't start with a capital that begins a real word
                # This is a heuristic: if the word fragment doesn't begin with the same
                # letter as a common English word start, it's garbage
                pass  # Let length/other checks handle it

    # Reject if whole text is just structural noise words
    lower_words = [w.lower().strip('.,;:()[]') for w in words]
    if all(w in _STRUCTURAL_NOISE for w in lower_words if w):
        return False

    # Reject if it looks like a fragmented title with slashes: "A/Bi", "M/S"
    if '/' in text and len(text) < 8:
        return False

    return True


def _normalize_concept(text: str) -> str:
    """Normalize whitespace and fix common OCR typography."""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip(' .,;:-–—')
    return text


# ─── Span Aggregation ────────────────────────────────────────────────────────

def _aggregate_line_spans(page_spans: List[Dict]) -> List[Dict]:
    """
    Group individual character spans on the same line into full line text.
    This fixes the #1 cause of fragmentation: PDF char-level spans joining as "D", "B", "M", "S"
    """
    if not page_spans:
        return []

    aggregated = []
    current = None

    for span in page_spans:
        if current is None:
            current = dict(span)
            continue

        # Same line (close y-position) and same font → merge
        same_line = abs(span.get('y', 0) - current.get('y', 0)) < 3
        same_font = span.get('size', 0) == current.get('size', 0)
        same_bold = span.get('bold', False) == current.get('bold', False)

        if same_line and same_font and same_bold:
            current['text'] = current['text'] + span['text']
        else:
            aggregated.append(current)
            current = dict(span)

    if current:
        aggregated.append(current)

    return aggregated


# ─── Main Extractor Class ─────────────────────────────────────────────────────

class HierarchyExtractor:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path

    def extract_hierarchy(self) -> List[Dict[str, Any]]:
        """
        Extracts a clean Unit → Topic hierarchy from a PDF.

        Pipeline:
          1. PyMuPDF span extraction with line aggregation
          2. OCR cleaning & concept validation
          3. Font-size analysis to identify headings vs topics
          4. Regex-based Unit/Chapter detection
          5. Fallback grouping if no explicit units found
        """
        logger.info(f"Extracting clean hierarchy from: {self.pdf_path}")

        try:
            doc = fitz.open(self.pdf_path)
        except Exception as e:
            logger.error(f"Could not open PDF: {e}")
            return []

        # ── Step 1: Collect raw spans with position info ───────────────────
        raw_spans = []
        for page_num, page in enumerate(doc):
            blocks = page.get_text("dict").get("blocks", [])
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_y = line.get("bbox", [0, 0, 0, 0])[1]
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if not txt:
                            continue
                        font = span.get("font", "")
                        raw_spans.append({
                            "text": txt,
                            "size": round(span.get("size", 10.0), 1),
                            "bold": ("bold" in font.lower() or "Bold" in font),
                            "page": page_num + 1,
                            "y": line_y,
                        })
        doc.close()

        if not raw_spans:
            return []

        # ── Step 2: Aggregate char-level spans into full line text ─────────
        aggregated = _aggregate_line_spans(raw_spans)

        # ── Step 3: Determine body font size (mode) ────────────────────────
        size_counts = Counter(round(s["size"], 1) for s in aggregated)
        body_size = size_counts.most_common(1)[0][0] if size_counts else 10.0
        heading_threshold = body_size + 1.5   # clearly larger than body text

        # ── Step 4: Build Unit → Topic tree ───────────────────────────────
        unit_pattern = re.compile(
            r"^(UNIT|CHAPTER|MODULE|SECTION|PART)\s*[\dIVXivx]+[:\s\-–—]?.*",
            re.IGNORECASE
        )

        hierarchy: List[Dict] = []
        current_unit: Optional[Dict] = None
        seen_topics: set = set()

        for span in aggregated:
            text = _normalize_concept(span["text"])
            size = span["size"]

            # Skip very short or very long text
            if len(text) < 3 or len(text) > 90:
                continue

            # ── Unit Header Detection ──────────────────────────────────────
            is_unit = bool(unit_pattern.match(text))
            is_huge = size > body_size + 4.0  # Very large → chapter title

            if is_unit or (is_huge and not current_unit):
                if not _is_clean_concept(text) and not is_unit:
                    continue
                current_unit = {
                    "type": "unit",
                    "name": text,
                    "page": span["page"],
                    "topics": []
                }
                hierarchy.append(current_unit)
                continue

            # ── Topic Detection ────────────────────────────────────────────
            if current_unit:
                is_heading_size = size >= heading_threshold
                is_bold_body = (size >= body_size and span["bold"] and len(text.split()) <= 8)

                if is_heading_size or is_bold_body:
                    # STRICT: must pass concept validation
                    if not _is_clean_concept(text):
                        continue
                    # No duplicates
                    key = text.lower().strip()
                    if key in seen_topics:
                        continue
                    # Don't re-add as a topic if it looks like a unit header
                    if unit_pattern.match(text):
                        continue

                    seen_topics.add(key)
                    current_unit["topics"].append({
                        "type": "topic",
                        "name": text,
                        "page": span["page"]
                    })

        # ── Step 5: Clean up empty units ──────────────────────────────────
        hierarchy = [u for u in hierarchy if u.get("topics")]

        # ── Step 6: Fallback — no units found, collect clean bold headings ─
        if not hierarchy:
            logger.warning("No unit headers found — using fallback heading collection")
            fallback_topics = []
            seen_fb: set = set()

            for span in aggregated:
                text = _normalize_concept(span["text"])
                size = span["size"]
                is_heading = size >= heading_threshold or (size >= body_size and span["bold"])

                if is_heading and _is_clean_concept(text):
                    key = text.lower().strip()
                    if key not in seen_fb and len(text.split()) <= 8:
                        seen_fb.add(key)
                        fallback_topics.append({
                            "type": "topic",
                            "name": text,
                            "page": span["page"]
                        })

            if fallback_topics:
                hierarchy = [{
                    "type": "unit",
                    "name": "Document Content",
                    "page": 1,
                    "topics": fallback_topics
                }]

        logger.info(
            f"Hierarchy extraction complete: {len(hierarchy)} units, "
            f"{sum(len(u['topics']) for u in hierarchy)} topics"
        )
        return hierarchy
