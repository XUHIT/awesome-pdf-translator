"""
Layout-preserving PDF translation module: Redact English text and write translated text
directly onto the original PDF. Images, tables, lines, and other non-text elements
are fully preserved.
"""

from dataclasses import dataclass, field
import re

import pymupdf


MATH_FONTS = {'CMMI', 'CMSY', 'CMBX', 'CMR', 'MSBM', 'CambriaMath', 'SymbolMT', 'CMEX', 'MSAM', 'CMMIB'}


@dataclass
class BlockSemantics:
    """Stable semantic IR for a text block."""
    role: str = "body"
    column_scope: str = "full"
    translate_policy: str = "translate"
    merge_policy: str = "mergeable"
    confidence: float = 0.5
    skip_reason: str = ""
    numbering_prefix: str = ""
    region_tags: set[str] = field(default_factory=set)


@dataclass
class WritebackPlan:
    """Precomputed rendering plan consumed by translate_pdf()."""
    column_key: str
    column_bounds: tuple[float, float]
    target_rect: pymupdf.Rect
    max_y: float
    style_kind: str
    preferred_fontsize: float
    min_fontsize: float
    preserve_formula_layout: bool = False


class PageLayout:
    """Detected page layout parameters."""
    def __init__(self):
        self.is_two_column = False
        self.page_width = 612.0
        self.page_height = 792.0
        self.left_col = (50, 295)      # (x0, x1)
        self.right_col = (300, 545)    # (x0, x1)
        self.full_width = (50, 545)    # (x0, x1)
        self.col_gap_center = 297.5    # center of column gap
        self.margin_bottom = 750.0
        self.header_height = 50.0      # y below which is header
        self.has_line_numbers = False

    def __repr__(self):
        mode = "two-column" if self.is_two_column else "single-column"
        return (f"PageLayout({mode}, L=[{self.left_col[0]:.0f},{self.left_col[1]:.0f}], "
                f"R=[{self.right_col[0]:.0f},{self.right_col[1]:.0f}], "
                f"linenum={self.has_line_numbers})")


def _quantile(values: list[float], q: float) -> float:
    """Simple linear-interpolated quantile for robust boundary estimation."""
    if not values:
        raise ValueError("values must not be empty")
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    q = max(0.0, min(1.0, q))
    pos = (len(vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def detect_layout(doc: pymupdf.Document) -> PageLayout:
    """Detect whether the PDF is single-column or two-column, and determine column boundaries.
    Analyzes text block x-coordinates across multiple pages to find the column structure."""
    layout = PageLayout()
    layout.page_width = doc[0].rect.width
    layout.page_height = doc[0].rect.height
    layout.has_line_numbers = _detect_line_numbers(doc)

    # Collect x0 values of body text blocks (skip tiny, header, footer)
    x0_values = []
    x1_values = []
    block_widths = []

    check_pages = min(8, len(doc))
    for pi in range(check_pages):
        page = doc[pi]
        pw, ph = page.rect.width, page.rect.height
        blocks = page.get_text("dict")["blocks"]
        for b in blocks:
            if b["type"] != 0:
                continue
            r = pymupdf.Rect(b["bbox"])
            # Skip tiny blocks, headers, footers
            if r.width < 50 or r.height < 8:
                continue
            if r.y0 < 45 or r.y1 > ph - 30:
                continue
            # Skip line number blocks
            if r.x0 < 45 and r.width < 30:
                continue
            # Only consider blocks with reasonable body text size
            spans = [s for l in b.get("lines", []) for s in l.get("spans", [])]
            if not spans:
                continue
            avg_fs = sum(s["size"] for s in spans) / len(spans)
            if avg_fs < 7 or avg_fs > 20:
                continue

            x0_values.append(r.x0)
            x1_values.append(r.x1)
            block_widths.append(r.width)

    if not x0_values:
        return layout

    pw = layout.page_width

    # Determine if two-column: check if x0 values cluster into two groups
    # Find the gap between columns by looking at x0 distribution
    sorted_x0 = sorted(x0_values)

    # Use the actual gap between left-column x1 and right-column x0
    # Left column blocks have x1 near the gap; right column blocks have x0 near the gap
    # Find the natural split point by looking for a gap in x0 values
    center = pw / 2

    # Classify blocks by whether their center is left or right of page center
    # Exclude narrow centered blocks (like "Anonymous") that span the gap
    left_blocks = [(x0, x1) for x0, x1, w in zip(x0_values, x1_values, block_widths)
                   if (x0 + x1) / 2 < center and w < pw * 0.55
                   and not (abs((x0 + x1) / 2 - center) < 15 and w < 100)]
    right_blocks = [(x0, x1) for x0, x1, w in zip(x0_values, x1_values, block_widths)
                    if (x0 + x1) / 2 >= center and w < pw * 0.55
                    and not (abs((x0 + x1) / 2 - center) < 15 and w < 100)]

    # Two-column if both sides have significant blocks and most blocks are narrow
    narrow_blocks = sum(1 for w in block_widths if w < pw * 0.55)
    wide_blocks = sum(1 for w in block_widths if w > pw * 0.6)

    if left_blocks and right_blocks and narrow_blocks > wide_blocks * 1.5:
        layout.is_two_column = True

        # Determine column boundaries robustly. Some papers contain a few abnormal
        # narrow blocks that jut far into the gutter or start unusually deep inside
        # a column (e.g. short notes, centered items, caption fragments). Using min/max
        # makes the column boxes overlap and breaks both rewriting and figure/table extraction.
        left_x0s = [x0 for x0, x1 in left_blocks]
        left_x1s = [x1 for x0, x1 in left_blocks]
        right_x0s = [x0 for x0, x1 in right_blocks]
        right_x1s = [x1 for x0, x1 in right_blocks]

        left_x0 = _quantile(left_x0s, 0.08)
        left_x1 = _quantile(left_x1s, 0.75)
        right_x0 = _quantile(right_x0s, 0.25)
        right_x1 = _quantile(right_x1s, 0.92)

        min_gap = max(10.0, pw * 0.02)
        if right_x0 - left_x1 < min_gap:
            center_guess = (_quantile(left_x1s, 0.65) + _quantile(right_x0s, 0.35)) / 2
            left_x1 = min(left_x1, center_guess - min_gap / 2)
            right_x0 = max(right_x0, center_guess + min_gap / 2)

        gap_center = (left_x1 + right_x0) / 2

        # Add small padding, but keep the gutter non-overlapping.
        left_x0 = max(left_x0 - 3, 0)
        left_x1 = min(left_x1 + 2, gap_center - 3)
        right_x0 = max(right_x0 - 2, gap_center + 3)
        right_x1 = min(right_x1 + 3, pw)

        layout.left_col = (left_x0, left_x1)
        layout.right_col = (right_x0, right_x1)
        layout.col_gap_center = gap_center
        layout.full_width = (max(left_x0, 0), min(right_x1, pw))
    else:
        layout.is_two_column = False
        # Single column: use actual block boundaries
        if layout.has_line_numbers:
            # ICLR-style with line numbers
            body_x0s = [x for x in x0_values if x > 80]
            layout.left_col = (min(body_x0s) - 3 if body_x0s else 50, max(x1_values) + 3)
        else:
            layout.left_col = (min(x0_values) - 3, max(x1_values) + 3)
        layout.right_col = layout.left_col
        layout.full_width = layout.left_col

    # Determine header height from actual header blocks
    for pi in range(min(3, len(doc))):
        page = doc[pi]
        blocks = page.get_text("dict")["blocks"]
        for b in blocks:
            if b["type"] != 0:
                continue
            r = pymupdf.Rect(b["bbox"])
            spans = [s for l in b.get("lines", []) for s in l.get("spans", [])]
            if not spans:
                continue
            avg_fs = sum(s["size"] for s in spans) / len(spans)
            text = "".join(s["text"] for s in spans).strip()
            # Header: small font, near top, spans full width
            if avg_fs < 8 and r.y0 < 50 and r.width > pw * 0.5:
                layout.header_height = max(layout.header_height, r.y1 + 5)

    layout.margin_bottom = layout.page_height - 40

    return layout


_STRUCTURAL_PREFIX_RE = re.compile(
    r'^\s*('
    r'(?:\(?\d+(?:\.\d+)*\)?)'
    r'|(?:[A-Z](?:\.\d+)*\.?)'
    r'|(?:[IVXLCDM]+\.?)'
    r'|(?:[a-z]\))'
    r')(?=\s+)'
)


def _single_line_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text or '').strip()


def _extract_structural_prefix(text: str) -> str:
    text_single = _single_line_text(text)
    m = _STRUCTURAL_PREFIX_RE.match(text_single)
    return m.group(1) if m else ""


def _is_heading_like(block: "TextBlock") -> bool:
    """Heuristic heading detector used by IR and merge policy."""
    text_single = _single_line_text(block.full_text)
    if not text_single or _is_caption(text_single):
        return False
    if len(text_single) > 160:
        return False

    prefix = _extract_structural_prefix(text_single)
    if prefix:
        # Numbered / appendix headings should be preserved even when font size is close to body text.
        if block.avg_font_size >= 8.0:
            return True

    if block.avg_font_size >= 11.5 and len(text_single) <= 120:
        return True

    # ALL CAPS / title-case short lines are often subsection headings.
    if block.avg_font_size >= 9.5 and block.bbox.height <= 28:
        if re.match(r'^[A-Z][A-Za-z0-9\s\-–—,:()]{3,}$', text_single) and len(text_single.split()) <= 12:
            return True
        if re.match(r'^[A-Z][A-Z0-9\s\-–—,:()]{3,}$', text_single) and len(text_single) <= 90:
            return True

    return False


def _get_block_column_scope(bbox: pymupdf.Rect, layout: PageLayout | None) -> str:
    if not layout:
        return "full"
    if not layout.is_two_column:
        return "full"
    if bbox.x0 < layout.col_gap_center - 20 and bbox.x1 > layout.col_gap_center + 20:
        return "full"
    cx = (bbox.x0 + bbox.x1) / 2
    return "left" if cx < layout.col_gap_center else "right"


class TextBlock:
    """A single PDF text block, corresponding to one translation unit."""

    def __init__(self, page_idx: int, block_dict: dict):
        self.page_idx = page_idx
        self.bbox = pymupdf.Rect(block_dict["bbox"])
        self.block_dict = block_dict
        self.skip = False
        self.full_text = self._extract_text()
        self.translated = ""
        self._math_ratio = self._calc_math_ratio()
        self.semantics = BlockSemantics()
        self.writeback_plan: WritebackPlan | None = None

    def _extract_text(self) -> str:
        parts = []
        for line in self.block_dict.get("lines", []):
            line_parts = []
            for span in line.get("spans", []):
                line_parts.append(span["text"])
            parts.append("".join(line_parts))
        return "\n".join(parts).strip()

    def _calc_math_ratio(self) -> float:
        """Calculate the ratio of math-font characters to total characters."""
        math_chars = 0
        total_chars = 0
        for line in self.block_dict.get("lines", []):
            for span in line.get("spans", []):
                n = len(span["text"])
                total_chars += n
                font = span["font"]
                if any(mf in font for mf in MATH_FONTS):
                    math_chars += n
        return math_chars / total_chars if total_chars > 0 else 0

    @property
    def has_heavy_math(self) -> bool:
        """Block has > 20% math font content."""
        return self._math_ratio > 0.2

    @property
    def has_some_math(self) -> bool:
        """Block contains any math-font span."""
        return self._math_ratio > 0.001

    @property
    def has_multi_size_math(self) -> bool:
        """Math spans have multiple font sizes (superscripts/subscripts)."""
        math_sizes = set()
        for line in self.block_dict.get("lines", []):
            for span in line.get("spans", []):
                if any(mf in span["font"] for mf in MATH_FONTS):
                    math_sizes.add(round(span["size"]))
        return len(math_sizes) >= 2

    @property
    def avg_font_size(self) -> float:
        sizes = []
        for line in self.block_dict.get("lines", []):
            for span in line.get("spans", []):
                sizes.append(span["size"])
        return sum(sizes) / len(sizes) if sizes else 10.0

    @property
    def max_font_size(self) -> float:
        sizes = []
        for line in self.block_dict.get("lines", []):
            for span in line.get("spans", []):
                sizes.append(span["size"])
        return max(sizes) if sizes else 10.0

    @property
    def primary_font(self) -> str:
        fonts = {}
        for line in self.block_dict.get("lines", []):
            for span in line.get("spans", []):
                f = span["font"]
                fonts[f] = fonts.get(f, 0) + len(span["text"])
        if not fonts:
            return ""
        return max(fonts, key=fonts.get)

    def _is_formula_adjacent(self, span: dict) -> bool:
        """Determine if a span should be merged into an adjacent formula cluster (subscripts or formula punctuation)."""
        body_size = self.avg_font_size
        text = span["text"].strip()
        if span["size"] < body_size * 0.82 and len(text) < 12:
            if not any('\u4e00' <= c <= '\u9fff' for c in text):
                return True
        if text in (',', '.', ';', ':', '(', ')', '[', ']', '{', '}',
                     '|', '/', '−', '-', '+', '=', '<', '>', '!'):
            if span["size"] < body_size * 0.85:
                return True
        return False

    @staticmethod
    def _trim_cluster(cluster: dict) -> dict:
        """Trim leading/trailing whitespace from formula clusters: remove pure-space spans and strip leading spaces."""
        spans = list(cluster["spans"])
        while spans and spans[0]["text"].strip() == "":
            spans = spans[1:]
        while spans and spans[-1]["text"].strip() == "":
            spans = spans[:-1]
        if not spans:
            return cluster
        first = spans[0]
        old_text = first["text"]
        new_text = old_text.lstrip()
        if new_text and new_text != old_text:
            removed = len(old_text) - len(new_text)
            old_bbox = first["bbox"]
            char_w = old_bbox.width / max(len(old_text), 1)
            new_x0 = old_bbox.x0 + removed * char_w
            spans[0] = {**first, "text": new_text,
                        "bbox": pymupdf.Rect(new_x0, old_bbox.y0, old_bbox.x1, old_bbox.y1)}
        new_rect = spans[0]["bbox"]
        text_parts = []
        for sp in spans:
            new_rect = new_rect | sp["bbox"]
            text_parts.append(sp["text"])
        return {"rect": new_rect, "text": "".join(text_parts), "spans": spans}

    def extract_math_clusters(self) -> list[dict]:
        """Extract contiguous math span clusters, returning [{'rect': Rect, 'text': str, 'spans': [...]}, ...].
        Small-size subscripts (e.g. c_label) and formula punctuation are merged into adjacent clusters.
        Leading/trailing whitespace spans are automatically trimmed."""
        clusters = []
        cur = None
        for line in self.block_dict.get("lines", []):
            for span in line.get("spans", []):
                is_math = any(mf in span["font"] for mf in MATH_FONTS)
                is_adj = (not is_math and cur is not None
                          and self._is_formula_adjacent(span))
                sr = pymupdf.Rect(span["bbox"])
                if is_math or is_adj:
                    span_info = {
                        "font": span["font"],
                        "size": span["size"],
                        "text": span["text"],
                        "bbox": sr,
                    }
                    if cur is None:
                        cur = {"rect": sr, "text": span["text"], "spans": [span_info]}
                    else:
                        cur["rect"] |= sr
                        cur["text"] += span["text"]
                        cur["spans"].append(span_info)
                else:
                    if cur is not None:
                        clusters.append(self._trim_cluster(cur))
                        cur = None
            if cur is not None:
                clusters.append(self._trim_cluster(cur))
                cur = None
        if cur is not None:
            clusters.append(self._trim_cluster(cur))
        return clusters

    def get_marked_text(self) -> tuple[str, list[dict]]:
        """
        Return (marked_text, formula_clusters).
        Math spans are replaced with <<F0>>, <<F1>>, ... placeholders for LLM translation.
        Clusters contain per-span data with leading/trailing whitespace trimmed.
        """
        if not self.has_some_math:
            return self.full_text, []

        clusters = []
        parts = []
        ci = 0

        for line in self.block_dict.get("lines", []):
            lp = []
            in_math = False
            cur_rect = None
            cur_text = ""
            cur_spans = []
            for span in line.get("spans", []):
                is_math = any(mf in span["font"] for mf in MATH_FONTS)
                is_adj = (not is_math and in_math
                          and self._is_formula_adjacent(span))
                sr = pymupdf.Rect(span["bbox"])
                if is_math or is_adj:
                    span_info = {
                        "font": span["font"],
                        "size": span["size"],
                        "text": span["text"],
                        "bbox": sr,
                    }
                    if not in_math:
                        in_math = True
                        cur_rect = sr
                        cur_text = span["text"]
                        cur_spans = [span_info]
                        lp.append(f"<<F{ci}>>")
                    else:
                        cur_rect |= sr
                        cur_text += span["text"]
                        cur_spans.append(span_info)
                else:
                    if in_math:
                        trimmed = self._trim_cluster({
                            "rect": cur_rect, "text": cur_text, "spans": cur_spans
                        })
                        clusters.append(trimmed)
                        ci += 1
                        in_math = False
                    lp.append(span["text"])
            if in_math:
                trimmed = self._trim_cluster({
                    "rect": cur_rect, "text": cur_text, "spans": cur_spans
                })
                clusters.append(trimmed)
                ci += 1
            parts.append("".join(lp))

        return "\n".join(parts).strip(), clusters

    def __repr__(self):
        preview = self.full_text[:50].replace('\n', ' ')
        return f"TextBlock(p{self.page_idx+1}, '{preview}...')"


def _is_caption(text: str) -> bool:
    """Check if text is a Figure/Table/Algorithm caption."""
    text_single = re.sub(r'\s+', ' ', text.strip())
    return bool(
        re.match(r'^(?:Figure|Fig\.?|Algorithm)\s*(?:\d+|[IVXLCDM]+)\s*[:\.]', text_single, re.IGNORECASE)
        or re.match(r'^Table\s*(?:\d+|[IVXLCDM]+)(?:\s*[:\.]|\s*$)', text_single, re.IGNORECASE)
        or re.match(r'^(?:TABLE|FIGURE|ALGORITHM)\s*(?:\d+|[IVXLCDM]+)(?:\s*[A-Z0-9][A-Z0-9\s,\-–—()=/\.]+)?$', text_single)
    )


def _is_caption_continuation(block: TextBlock, page_blocks: list[TextBlock],
                             layout: PageLayout | None = None) -> bool:
    """Short line directly below a caption, e.g. 'SECOND BEST ARE UNDERLINED.'"""
    text_single = re.sub(r'\s+', ' ', block.full_text.strip())
    if not text_single or _is_caption(text_single):
        return False
    if block.avg_font_size > 8.2 or len(text_single) > 120 or block.bbox.height > 22:
        return False
    if not re.search(r'\b[A-Za-z]{2,}\b', text_single):
        return False

    block_col_x0, _ = _get_column_bounds(block.bbox, siblings=[o.bbox for o in page_blocks if o is not block], layout=layout)
    for other in page_blocks:
        if other is block or not _is_caption(other.full_text):
            continue
        other_col_x0, _ = _get_column_bounds(other.bbox, siblings=[o.bbox for o in page_blocks if o is not other], layout=layout)
        if abs(block_col_x0 - other_col_x0) > 20:
            continue
        gap = block.bbox.y0 - other.bbox.y1
        if gap < -2 or gap > 28:
            continue
        x_overlap = min(block.bbox.x1, other.bbox.x1) - max(block.bbox.x0, other.bbox.x0)
        if x_overlap > min(60, block.bbox.width * 0.35):
            return True
    return False


def _skip_reason_for_block(block: TextBlock, page_idx: int, page_rect: pymupdf.Rect,
                           layout: PageLayout | None = None) -> str:
    """Return the skip reason for a text block, or '' if it is translatable."""
    text = block.full_text.strip()
    bbox = block.bbox

    if not text or len(text) < 2:
        return "empty"

    text_single = re.sub(r'\s+', ' ', text).strip()

    # Side preprint metadata such as vertical arXiv marks should not be translated.
    if re.search(r'arXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?', text_single, re.IGNORECASE):
        if bbox.width < page_rect.width * 0.15 or bbox.x0 < page_rect.width * 0.08 or bbox.x1 > page_rect.width * 0.92:
            return "metadata"

    # Page number at bottom
    if bbox.y0 > page_rect.height * 0.92:
        if len(text) <= 5 and text.replace(" ", "").isdigit():
            return "page_number"

    # Known review footnote on first page
    if page_idx == 0 and bbox.y0 > page_rect.height * 0.90 and block.avg_font_size <= 8.2:
        return "review_footnote"

    # Header detection: use layout-aware header height
    header_h = layout.header_height if layout else page_rect.height * 0.075
    if bbox.y0 < header_h and block.avg_font_size < 8 and bbox.width > page_rect.width * 0.45:
        return "header"
    if page_idx > 0 and bbox.y0 < header_h and len(text) < 120:
        if block.avg_font_size < 8:
            return "header"
        if not (layout and layout.is_two_column) and len(text) < 120:
            return "header"

    # Line number blocks (only for single-column with line numbers)
    if layout and layout.has_line_numbers:
        if bbox.x0 < 42 and bbox.width < 30:
            return "line_number"
    elif not layout:
        if bbox.x0 < 42 and bbox.width < 30:
            return "line_number"

    # Standalone equations should be preserved, not translated as prose
    if _looks_like_standalone_equation(text):
        return "equation"

    # Pure math blocks: only skip standalone formulas (equations, not prose)
    if block.has_heavy_math and len(text) < 80 and not _looks_like_equation_sentence(text):
        return "equation"

    # Short blocks with complex math (subscripts, equation numbers)
    if block.has_some_math and len(text) < 50:
        if block.has_multi_size_math and not _looks_like_equation_sentence(text):
            return "equation"
        if re.search(r'\(\d{1,2}\)\s*$', text) and not _looks_like_equation_sentence(text):
            return "equation"

    # Very small font (figure labels, etc.) — but keep captions / equation prose
    if _is_small_figure_label(block):
        return "figure_label"

    # Algorithm/pseudocode text-based detection (safety net for boxes without horizontal rules)
    algo_kw_pat = re.compile(
        r'(?:^|\n)\s*(?:'
        r'(?:Require|Input|Output|Ensure)\s*:'
        r'|(?:if|else|end\s+if|end\s+for|end\s+while|for\s+each|for\s+all|repeat|until|return|do|then|while)\b'
        r')', re.IGNORECASE
    )
    algo_kw_count = len(algo_kw_pat.findall(text))
    if algo_kw_count >= 3:
        return "algorithm"
    if re.match(r'^Algorithm\s+\d', text_single, re.IGNORECASE) and algo_kw_count >= 1:
        return "algorithm"

    # Blocks that are just punctuation/symbols
    cleaned = re.sub(r'[\s\.\,\;\:\-\—\–\…\·\•\✓\✗\◦\|\(\)\[\]\{\}]', '', text)
    if len(cleaned) < 2:
        return "punctuation"

    # Pure number blocks
    if re.match(r'^[\d\s\.\,\-]+$', text) and len(text) < 20:
        return "numeric"

    return ""


def _should_skip(block: TextBlock, page_idx: int, page_rect: pymupdf.Rect,
                 layout: PageLayout | None = None) -> bool:
    """Determine if a text block should be skipped (not translated)."""
    return bool(_skip_reason_for_block(block, page_idx, page_rect, layout=layout))


def _is_reference_heading(block: TextBlock) -> bool:
    text = block.full_text.strip()
    text_single = text.replace('\n', ' ').strip()
    # Exact match: "References"
    if re.match(r'^References$', text_single, re.IGNORECASE) and block.avg_font_size >= 8.5:
        return True
    # Fused match: "References Abhishek..." or "ReferencesAbhishek..." — heading glued to first entry
    if re.match(r'^References\s*[A-Z]', text_single) and block.avg_font_size >= 8.5:
        return True
    return False


def _is_appendix_heading(block: TextBlock) -> bool:
    """Check if block is an appendix heading (exits the references section)."""
    text = block.full_text.strip()
    # Normalize multi-line headings like "A\nAPPENDIX"
    text_single = text.replace('\n', ' ')
    if block.avg_font_size >= 10:
        if re.match(r'^(Appendix|Supplementary)', text_single, re.IGNORECASE):
            return True
        # Match "A APPENDIX" or "A\nAPPENDIX" or "AAPPENDIX" pattern
        if re.match(r'^[A-Z]\s*(APPENDIX|Appendix)', text_single):
            return True
    if re.match(r'^[A-Z]\.\s', text) and block.avg_font_size >= 10:
        return True
    return False


def _is_table_content(block: TextBlock) -> bool:
    """Detect table/algorithm content (not translated): data rows with many numbers, headers, pseudocode, property rows.
    IMPORTANT: Paragraphs with inline math should NOT be classified as table content."""
    text = block.full_text
    raw = block.block_dict

    # Never treat captions as table content
    if _is_caption(text.strip()):
        return False

    # Skip detection for large-font blocks (titles, section headings)
    if block.avg_font_size >= 12:
        return False

    # Skip detection for section headings (large font, short text with section number pattern)
    if block.avg_font_size >= 8.5:
        text_single = text.replace('\n', ' ').strip()
        # Match "1 INTRO", "3.1 METHOD", "A APPENDIX", "A.1 ANALYSIS", "B TITLE" etc.
        if re.match(r'^[A-Z]?\d*(\.\d+)*\s+[A-Z][a-zA-Z\s\-:()]{4,}', text_single) and len(text_single) < 80:
            return False
        if re.match(r'^[A-Z]\d*(\.\d+)?\s+[A-Z]{2}[A-Z\s]{4,}$', text_single) and len(text_single) < 80:
            return False

    # Paragraph-like prose should NOT be treated as table content
    text_stripped = text.strip()

    # Formula explanation prose / subsection lead-ins
    if re.match(r'^(where|which|the|this|that|these|those|a |an |in |on |for |we |it |is |are |was |were |has |have |had |our |its |to |of |by |as |at |from |with |each|since|after|before|when|while|if |or |and |but |not |all |any |both |such|here|thus|hence|note|let |given|using|based|under|over|between|among|within|without|during|through|into|upon|about|also|then|than|only|even|still|already|however|therefore|moreover|furthermore|additionally|specifically|particularly|namely|i\.e\.|e\.g\.)', text_stripped, re.IGNORECASE):
        return False

    # Subsection-like prose, e.g. "a) RMSNorm: We adopt ..."
    if re.match(r'^[a-z]\)\s+[A-Z]', text_stripped):
        return False

    # Normal prose sentence beginning with a capitalized word
    if re.match(r'^[A-Z][a-z]{3,}', text_stripped) and len(text_stripped) > 60:
        return False

    text_single = re.sub(r'\s+', ' ', text_stripped)
    compact = text_single.replace(' ', '')

    # Appendix tables often use single-line rows / fused headers that may miss
    # region-based detection. Catch these table-like headers/rows explicitly.
    if re.search(
        r'(DatasetDimHistoryLengthPredictionLengthDatasetSizeFrequencyInformation'
        r'|MethodNorPool|ModelsSimDiff|DatasetsMSE|N\.I\.NorPool)',
        compact,
        re.IGNORECASE,
    ):
        return True

    tuple_triplet = re.search(r'\(\s*\d{2,6}\s*,\s*\d{2,6}\s*,\s*\d{2,6}\s*\)', text_single)
    time_token = re.search(r'\b(?:Hourly|Daily|mins?|hours?|days?|weeks?|months?)\b', text_single, re.IGNORECASE)
    info_token = re.search(r'\b(?:Electricity|Energy|Economy|Weather|Transportation|Wind\s*Power)\b', text_single, re.IGNORECASE)
    numeric_groups = len(re.findall(r'\d+(?:\.\d+)?', text_single))
    if tuple_triplet and (time_token or info_token):
        return True
    if numeric_groups >= 5 and len(text_single) < 150 and (time_token or info_token):
        if not re.search(r'[.!?;:]\s+[A-Z]', text_single):
            return True

    if text.count('✓') + text.count('✗') >= 3:
        return True

    stripped = text.replace(' ', '').replace('\n', '')
    if not stripped:
        return False

    # High digit ratio — but require higher threshold to avoid false positives on math-heavy paragraphs
    digits = sum(1 for c in stripped if c.isdigit() or c in '.±')
    if len(stripped) > 10 and digits / len(stripped) > 0.45:
        return True

    lines = text.strip().split('\n')
    if len(lines) >= 2:
        numbered = sum(1 for l in lines if re.match(r'^\s*\d{1,2}\s*:', l.strip()))
        if numbered >= 2:
            return True

    if re.match(r'^Algorithm\s+\d', text.strip()):
        return False

    if any(sym in text for sym in ('←', '→', '⊂', '⊃', '⊆', '⊇')):
        arrow_count = text.count('←') + text.count('→')
        if arrow_count >= 2:
            return True

    all_spans = [s for line in raw.get("lines", []) for s in line.get("spans", [])]
    n_pdf_lines = len(raw.get("lines", []))

    if all_spans:
        avg_sp_len = sum(len(s["text"]) for s in all_spans) / len(all_spans)
        # Only flag as table if very short spans AND block is short
        # Exclude blocks that look like paragraphs (long total text)
        if n_pdf_lines >= 4 and avg_sp_len < 8 and len(stripped) < 80:
            if block.avg_font_size < 12:
                return True

    if re.search(r'\[[\w\s,\-\./]+(?:,\s*[\w\s\-\./]+)+\]', text):
        # Only if the block is mostly this pattern (not a paragraph mentioning a list)
        if len(text) < 60:
            return True

    return False


def _classify_block_semantics(
    block: TextBlock,
    page_idx: int,
    page_rect: pymupdf.Rect,
    layout: PageLayout | None = None,
    *,
    table_regions: list[pymupdf.Rect] | None = None,
    algorithm_regions: list[pymupdf.Rect] | None = None,
    in_references: bool = False,
    skip_references: bool = True,
    skip_tables: bool = True,
) -> BlockSemantics:
    """Classify a block into a stable semantic IR before translation/writeback."""
    text_single = _single_line_text(block.full_text)
    semantics = BlockSemantics(
        role="body",
        column_scope=_get_block_column_scope(block.bbox, layout),
        translate_policy="translate",
        merge_policy="mergeable",
        confidence=0.55,
        numbering_prefix=_extract_structural_prefix(text_single),
    )

    if _is_caption(text_single):
        semantics.role = "caption"
        semantics.merge_policy = "non_mergeable"
        semantics.confidence = 0.98
        return semantics

    if _is_heading_like(block):
        semantics.role = "heading"
        semantics.merge_policy = "non_mergeable"
        semantics.confidence = 0.9

    if skip_references and _is_reference_heading(block):
        semantics.role = "reference_heading"
        semantics.translate_policy = "keep_original"
        semantics.merge_policy = "non_mergeable"
        semantics.skip_reason = "references"
        semantics.confidence = 0.98
        return semantics

    if _is_appendix_heading(block):
        semantics.role = "heading"
        semantics.merge_policy = "non_mergeable"
        semantics.confidence = 0.95

    if in_references and skip_references and semantics.role != "heading":
        semantics.role = "reference"
        semantics.translate_policy = "keep_original"
        semantics.merge_policy = "non_mergeable"
        semantics.skip_reason = "references"
        semantics.confidence = 0.98
        return semantics

    skip_reason = _skip_reason_for_block(block, page_idx, page_rect, layout=layout)
    if skip_reason:
        skip_role = {
            "equation": "equation",
            "figure_label": "figure_label",
            "algorithm": "algorithm",
            "header": "header",
            "review_footnote": "footer",
            "page_number": "footer",
            "line_number": "line_number",
            "metadata": "metadata",
        }.get(skip_reason, "metadata")
        semantics.role = skip_role
        semantics.translate_policy = "keep_original"
        semantics.merge_policy = "non_mergeable"
        semantics.skip_reason = skip_reason
        semantics.confidence = 0.96
        return semantics

    if algorithm_regions and any(_block_in_table_region(block.bbox, r) for r in algorithm_regions):
        semantics.role = "algorithm"
        semantics.translate_policy = "keep_original"
        semantics.merge_policy = "non_mergeable"
        semantics.skip_reason = "algorithm_region"
        semantics.confidence = 0.98
        return semantics

    in_table_region = False
    if skip_tables and table_regions and not _is_caption(text_single) and not _is_heading_like(block):
        in_table_region = any(_block_in_table_region(block.bbox, r) for r in table_regions)
    if in_table_region:
        semantics.role = "table_cell"
        semantics.translate_policy = "keep_original"
        semantics.merge_policy = "non_mergeable"
        semantics.skip_reason = "table_region"
        semantics.region_tags.add("table")
        semantics.confidence = 0.98
        return semantics

    if skip_tables and _is_table_content(block):
        semantics.role = "table_cell"
        semantics.translate_policy = "keep_original"
        semantics.merge_policy = "non_mergeable"
        semantics.skip_reason = "table_content"
        semantics.region_tags.add("table")
        semantics.confidence = 0.9
        return semantics

    return semantics


def _collect_horizontal_lines(page: pymupdf.Page,
                              min_width: float = 100) -> list[tuple[float, float, float]]:
    """Collect horizontal lines from page drawings. Returns (x0, y, x1) tuples."""
    h_lines: list[tuple[float, float, float]] = []
    header_band = page.rect.height * 0.10
    footer_band = page.rect.height * 0.90
    for d in page.get_drawings():
        for item in d.get("items", []):
            if item[0] != "l":
                continue
            p1, p2 = item[1], item[2]
            width = abs(p1.x - p2.x)
            if abs(p1.y - p2.y) >= 2 or width <= min_width:
                continue
            y = (p1.y + p2.y) / 2
            # Ignore almost full-width header/footer separators near page edges,
            # but keep wide rules in the page body because appendix tables often
            # span nearly the full text width.
            if width > page.rect.width * 0.8 and (y < header_band or y > footer_band):
                continue
            h_lines.append((min(p1.x, p2.x), p1.y, max(p1.x, p2.x)))
    h_lines.sort(key=lambda x: (x[1], x[0]))
    return h_lines


def _detect_table_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Detect table regions on a page by finding groups of horizontal lines.
    Returns a list of Rects covering each table area.
    Extends y0 upward by 12pt to include table headers that sit just above the first rule.
    """
    h_lines = _collect_horizontal_lines(page)
    if len(h_lines) < 3:
        return []

    regions: list[pymupdf.Rect] = []
    group: list[tuple[float, float, float]] = [h_lines[0]]

    def flush_group(g: list[tuple[float, float, float]]):
        if len(g) < 3:
            return
        x0 = min(item[0] for item in g) - 10
        x1 = max(item[2] for item in g) + 6
        y0 = min(item[1] for item in g) - 12
        y1 = max(item[1] for item in g) + 5
        regions.append(pymupdf.Rect(x0, y0, x1, y1))

    for i in range(1, len(h_lines)):
        prev = group[-1]
        cur = h_lines[i]
        close_y = cur[1] - prev[1] < 80
        overlap_x = min(prev[2], cur[2]) - max(prev[0], cur[0]) > 20
        if close_y and overlap_x:
            group.append(cur)
        else:
            flush_group(group)
            group = [cur]

    flush_group(group)
    return regions


def _detect_algorithm_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Detect algorithm/pseudocode box regions bounded by horizontal rules.
    Algorithm boxes typically have 2-3 horizontal rules with the same x-range
    spanning a large vertical distance (unlike tables which have many close rules).
    We identify them by finding an 'Algorithm' keyword text block and the
    bounding horizontal rules above and below it.
    """
    h_lines = _collect_horizontal_lines(page, min_width=80)
    if len(h_lines) < 2:
        return []

    algo_blocks: list[pymupdf.Rect] = []
    for b in page.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        spans = [s for line in b.get('lines', []) for s in line.get('spans', [])]
        text = ''.join(s['text'] for s in spans).strip()
        if re.match(r'Algorithm\s+\d', text, re.IGNORECASE):
            algo_blocks.append(pymupdf.Rect(b['bbox']))

    regions: list[pymupdf.Rect] = []
    for ab in algo_blocks:
        ab_cx = (ab.x0 + ab.x1) / 2
        above = [l for l in h_lines
                 if l[1] < ab.y0 + 5 and l[0] < ab_cx < l[2]]
        below = [l for l in h_lines
                 if l[1] > ab.y1 - 5 and l[0] < ab_cx < l[2]]
        if not above or not below:
            continue
        top_line = max(above, key=lambda l: l[1])
        bot_line = min(below, key=lambda l: l[1])
        x0 = min(top_line[0], bot_line[0]) - 4
        x1 = max(top_line[2], bot_line[2]) + 4
        regions.append(pymupdf.Rect(x0, top_line[1] - 2, x1, bot_line[1] + 2))
    return regions


def _block_in_table_region(block_bbox: pymupdf.Rect, region: pymupdf.Rect) -> bool:
    """Check whether a text block is genuinely inside a detected table region.
    Require both y overlap and meaningful x overlap to avoid cross-column false positives."""
    block_center_y = (block_bbox.y0 + block_bbox.y1) / 2
    if not (region.y0 <= block_center_y <= region.y1):
        return False
    x_overlap = min(block_bbox.x1, region.x1) - max(block_bbox.x0, region.x0)
    return x_overlap > min(40, block_bbox.width * 0.35) and x_overlap > 0


def _looks_like_equation_sentence(text: str) -> bool:
    """A prose/equation line that should still be translated, even if it contains formulas."""
    text = text.strip()
    if len(text) < 20:
        return False
    if re.match(r'^(where|for|with|and|then|thus|hence|since|given|let|denoting|ensuring)\b', text, re.IGNORECASE):
        return True
    if re.search(r'\b(where|for|with|denoting|ensuring|configuration|dimension|projection|matrix|causality)\b', text, re.IGNORECASE):
        return True
    return False


def _looks_like_standalone_equation(text: str) -> bool:
    """Detect standalone displayed equations, which should not be translated inline."""
    text = text.strip()
    if not text:
        return False
    if re.search(r'\(\d{1,2}\)\s*$', text):
        return True

    # Long prose blocks that merely contain inline symbols / variables should not be
    # treated as displayed equations.
    text_single = re.sub(r'\s+', ' ', text)
    if len(text_single) >= 140:
        return False
    if _looks_like_equation_sentence(text_single) or _looks_like_prose_formula_fragment(text_single):
        return False
    if re.search(r'\b(the|this|that|these|those|query|key|value|projection|layer|embedding|attention|module|design|patch|token|forecasting|model|sequence|variable|history|trend)\b', text_single, re.IGNORECASE):
        return False

    # Mostly symbols / formula structure with little prose
    letters = sum(1 for c in text_single if c.isalpha())
    cjk = sum(1 for c in text_single if '\u4e00' <= c <= '\u9fff')
    symbols = sum(1 for c in text_single if c in '=+−-*/^_{}[]()<>|∈∑∏⊤⊙µσϵ˜ˆ')
    return cjk == 0 and symbols >= 3 and letters <= max(10, len(text_single) * 0.35) and len(text_single) < 140


def _looks_like_prose_formula_fragment(text: str) -> bool:
    """A line with some formulas but still clearly part of prose, not a standalone display equation."""
    text = text.strip()
    if len(text) < 20:
        return False
    if _looks_like_equation_sentence(text):
        return True

    lower_words = re.findall(r'\b[a-z]{3,}\b', text)
    if len(lower_words) >= 2:
        return True

    if re.search(r'\b(and|or|with|for|from|that|which|using|based|selecting|simulating|training|validation|availability|learning|configuration|experiments|results)\b', text, re.IGNORECASE):
        if re.search(r'\b[a-z]{3,}\b', text):
            return True

    return False


def _has_sentence_punctuation(text: str) -> bool:
    """Treat real sentence punctuation as punctuation, but ignore decimal dots like 0.25.
    Colons (:) are NOT treated as sentence punctuation because they are very common
    in figure-internal labels like '(a) For Each Variable i :'."""
    text = text.strip()
    return bool(re.search(r'[!?。；;]|(?<!\d)\.(?!\d)', text))



def _is_small_figure_label(block: TextBlock) -> bool:
    text = block.full_text.strip()
    text_single = text.replace('\n', ' ').strip()

    if _is_caption(text):
        return False

    # ── Pattern-based early catches (before equation guards) ──
    # These patterns are clearly figure-internal and should always be skipped,
    # even if they happen to look like equations or equation sentences.

    # Pure digit strings like "240 480 960" (concatenated axis tick labels)
    if re.fullmatch(r'[\d\s.]+', text_single):
        return True

    # Legend / axis patterns: "=0=0.02=0.05=0.10", "σ=0", "σ=0.02"
    if re.fullmatch(r'[=σ\d.\s]+', text_single):
        return True

    # Short blocks that are just "+" symbols or similar non-text markers
    if re.fullmatch(r'[+\-×·=\s]+', text_single):
        return True

    # Figure sub-label patterns: "(a) For Each Variable i :", "(d) ...", "(b) Only Among ..."
    # These are short, start with (letter), and are inside figures.
    if (re.match(r'^\([a-z]\)\s', text_single)
            and block.avg_font_size <= 9.0
            and block.bbox.width <= 200
            and len(text_single) <= 80):
        return True

    # Mixed number+label like "0.195WF-05" — small font, narrow, no sentence structure
    if (block.avg_font_size <= 7.0
            and block.bbox.width <= 80
            and re.search(r'\d.*[A-Z]', text_single)
            and not _has_sentence_punctuation(text_single)):
        return True

    # ── Guard: keep real equations and equation sentences ──
    if _looks_like_equation_sentence(text) or _looks_like_standalone_equation(text):
        return False

    # Keep normal section headings like "3 Method" / "A. Problem Formulation" / "A.2 More Results"
    # But NOT small-font axis labels that happen to start with digits (e.g. "240 480 960").
    if (re.match(r'^([A-Z](?:\.\d+)*\.?|[IVX]+\.|\d+(?:\.\d+)*)\s+', text_single)
            and block.avg_font_size >= 8.0):
        return False

    # Ultra-small text is almost always plot axes / legends / markers, not prose.
    if block.avg_font_size <= 6.0 and block.bbox.height <= 20 and block.bbox.width <= 260:
        return True

    # Typical figure/diagram labels: short phrases, narrow width, not a full sentence
    if block.bbox.width <= 180 and len(text_single) <= 60 and block.avg_font_size <= 9.2:
        if not _has_sentence_punctuation(text_single):
            return True

    # Very small plot / legend text, even if concatenated into a longer OCR-like line
    if block.avg_font_size < 7.2 and block.bbox.width <= 220:
        if not _has_sentence_punctuation(text_single):
            return True

    # Extra small labels should usually be skipped, unless they look like a short caption continuation.
    if block.avg_font_size < 7.2 and len(text_single) <= 80:
        if not _has_sentence_punctuation(text_single):
            return True
        if not re.search(r'\b[A-Za-z]{2,}\b.*\b[A-Za-z]{2,}\b', text_single):
            return True

    return False


def _split_formula_prefix(block_dict: dict, page_idx: int) -> tuple[dict | None, dict | None]:
    """Split a block that starts with standalone formula lines (high math ratio + formula number).
    Returns (formula_block_dict, text_block_dict) or (None, None) if no split needed.
    The formula part will be skipped; the text part will be translated."""
    lines = block_dict.get("lines", [])
    if len(lines) < 3:
        return None, None

    # Find the split point: consecutive formula lines at the start
    # A formula line has high math ratio or is a formula number like "(5)"
    split_idx = 0
    for i, line in enumerate(lines):
        spans = line.get("spans", [])
        line_text = "".join(s["text"] for s in spans).strip()
        total_chars = sum(len(s["text"]) for s in spans)
        math_chars = sum(len(s["text"]) for s in spans if any(mf in s["font"] for mf in MATH_FONTS))
        math_ratio = math_chars / total_chars if total_chars > 0 else 0

        # Formula line: high math ratio or formula number like "(5)", "(8)".
        # Guard against prose lines such as "Tokens from ..." / "Where ...",
        # but do not reject variable-led lines like "PN = ..." or "Vi = ...".
        starts_with_prose = bool(re.match(
            r'^(where|for|with|and|then|thus|hence|since|given|let|denoting|ensuring|the|this|that|these|those|tokens?|here|therefore|following|concretely)\b',
            line_text,
            re.IGNORECASE,
        ))
        starts_with_long_word = bool(re.match(r'^[A-Z][a-z]{3,}\s', line_text))
        looks_like_prose = _looks_like_prose_formula_fragment(line_text)
        is_formula_line = math_ratio > 0.4 and not looks_like_prose and not starts_with_prose and not starts_with_long_word
        is_formula_number = bool(re.match(r'^\(\d{1,2}\)$', line_text))

        if is_formula_line or is_formula_number:
            split_idx = i + 1
        else:
            break

    if split_idx == 0 or split_idx >= len(lines):
        return None, None

    # Build two sub-block dicts
    formula_lines = lines[:split_idx]
    text_lines = lines[split_idx:]

    # Compute bboxes
    def lines_bbox(ls):
        x0 = min(pymupdf.Rect(l["bbox"]).x0 for l in ls)
        y0 = min(pymupdf.Rect(l["bbox"]).y0 for l in ls)
        x1 = max(pymupdf.Rect(l["bbox"]).x1 for l in ls)
        y1 = max(pymupdf.Rect(l["bbox"]).y1 for l in ls)
        return (x0, y0, x1, y1)

    f_bbox = lines_bbox(formula_lines)
    t_bbox = lines_bbox(text_lines)

    formula_bd = {
        "type": 0,
        "bbox": f_bbox,
        "lines": formula_lines,
    }
    text_bd = {
        "type": 0,
        "bbox": t_bbox,
        "lines": text_lines,
    }
    return formula_bd, text_bd


def _split_formula_suffix(block_dict: dict, page_idx: int) -> tuple[dict | None, dict | None]:
    """Split a block that ends with standalone formula lines.
    Returns (text_block_dict, formula_block_dict) or (None, None) if no split needed.
    Also handles 'sandwich' cases where a short label line (e.g. underbrace text)
    follows pure math lines at the end."""
    lines = block_dict.get("lines", [])
    if len(lines) < 3:
        return None, None

    # Find formula lines at the end, allowing short non-math label lines
    # (e.g. "mean–mean" under an underbrace) to be included in the formula part.
    # Strategy: scan from end, track pending short labels that might be part of formula.
    split_idx = len(lines)
    consecutive_math = 0
    pending_short_labels = 0  # short non-math lines seen before any math line
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        spans = line.get("spans", [])
        line_text = "".join(s["text"] for s in spans).strip()
        total_chars = sum(len(s["text"]) for s in spans)
        math_chars = sum(len(s["text"]) for s in spans if any(mf in s["font"] for mf in MATH_FONTS))
        math_ratio = math_chars / total_chars if total_chars > 0 else 0

        looks_like_prose = _looks_like_prose_formula_fragment(line_text)
        is_formula_line = math_ratio > 0.4 and not looks_like_prose
        is_formula_number = bool(re.match(r'^\(\d{1,2}\)$', line_text))
        is_short_label = total_chars <= 15

        if is_formula_line or is_formula_number:
            split_idx = i
            consecutive_math += 1
            # If we had pending short labels before this math line, they're part of formula
            pending_short_labels = 0
        elif is_short_label and consecutive_math == 0 and pending_short_labels < 2:
            # Short label at the very end, before we've seen any math — tentatively include
            pending_short_labels += 1
            split_idx = i
        elif is_short_label and consecutive_math >= 1:
            # Short label after math lines — include as part of formula
            split_idx = i
        else:
            break

    # If we only found short labels but no math lines, don't split
    if consecutive_math == 0:
        return None, None

    if split_idx >= len(lines) or split_idx == 0:
        return None, None

    text_lines = lines[:split_idx]
    formula_lines = lines[split_idx:]

    def lines_bbox(ls):
        x0 = min(pymupdf.Rect(l["bbox"]).x0 for l in ls)
        y0 = min(pymupdf.Rect(l["bbox"]).y0 for l in ls)
        x1 = max(pymupdf.Rect(l["bbox"]).x1 for l in ls)
        y1 = max(pymupdf.Rect(l["bbox"]).y1 for l in ls)
        return (x0, y0, x1, y1)

    t_bbox = lines_bbox(text_lines)
    f_bbox = lines_bbox(formula_lines)

    text_bd = {
        "type": 0,
        "bbox": t_bbox,
        "lines": text_lines,
    }
    formula_bd = {
        "type": 0,
        "bbox": f_bbox,
        "lines": formula_lines,
    }
    return text_bd, formula_bd


def extract_text_blocks(
    doc: pymupdf.Document,
    skip_references: bool = True,
    skip_tables: bool = True,
    layout: PageLayout | None = None,
) -> list[TextBlock]:
    """
    Extract all text blocks from the PDF.
    Skips only page numbers, sidebars, and small in-figure text.
    Titles, authors, abstracts, figure/table captions, footnotes, etc. are all kept for translation.
    """
    all_blocks = []
    in_references = False

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_rect = page.rect
        raw_blocks = page.get_text("dict")["blocks"]

        # Detect table and algorithm regions on this page
        table_regions = _detect_table_regions(page) if skip_tables else []
        algorithm_regions = _detect_algorithm_regions(page)

        for b in raw_blocks:
            if b["type"] != 0:
                continue

            tb = TextBlock(page_idx, b)

            # Split blocks that contain standalone formula lines mixed with text
            # BEFORE the generic skip checks, otherwise prose+equation blocks may be
            # dropped as a whole and never get a chance to recover their text part.
            if tb.has_some_math and len(tb.full_text) > 80:
                # Try splitting formula prefix (formula at start of block)
                f_bd, t_bd = _split_formula_prefix(b, page_idx)
                if f_bd and t_bd:
                    text_tb = TextBlock(page_idx, t_bd)
                    text_tb._adjacent_formula_bbox = pymupdf.Rect(f_bd["bbox"])
                    tb = text_tb
                else:
                    # Try splitting formula suffix (formula at end of block)
                    t_bd2, f_bd2 = _split_formula_suffix(b, page_idx)
                    if t_bd2 and f_bd2:
                        text_tb2 = TextBlock(page_idx, t_bd2)
                        text_tb2._adjacent_formula_bbox = pymupdf.Rect(f_bd2["bbox"])
                        tb = text_tb2

            semantics = _classify_block_semantics(
                tb,
                page_idx,
                page_rect,
                layout=layout,
                table_regions=table_regions,
                algorithm_regions=algorithm_regions,
                in_references=in_references,
                skip_references=skip_references,
                skip_tables=skip_tables,
            )
            tb.semantics = semantics

            if skip_references and not in_references and semantics.role == "reference_heading":
                in_references = True
                tb.skip = True
                continue

            if in_references and skip_references and semantics.role == "heading" and _is_appendix_heading(tb):
                in_references = False
                tb.semantics.translate_policy = "translate"
                tb.semantics.skip_reason = ""
            elif semantics.translate_policy != "translate":
                tb.skip = True
                continue

            all_blocks.append(tb)

    # ── Post-process: merge adjacent blocks with tiny vertical gap ──
    # When two consecutive blocks in the same column have < 3pt gap and both
    # look like body text (not captions, not headings, not standalone equations),
    # merge them so the translator gets a single larger write area.
    if layout and layout.is_two_column:
        merged = []
        i = 0
        while i < len(all_blocks):
            cur = all_blocks[i]
            # Try to merge with the next block
            if i + 1 < len(all_blocks):
                nxt = all_blocks[i + 1]
                # Same page, same column, tiny gap, at least one block is a small fragment
                if (cur.page_idx == nxt.page_idx
                    and abs(cur.bbox.y1 - nxt.bbox.y0) < 3.0
                    and abs(cur.bbox.x0 - nxt.bbox.x0) < 30
                    and not _is_caption(cur.full_text)
                    and not _is_caption(nxt.full_text)
                    and cur.semantics.merge_policy == "mergeable"
                    and nxt.semantics.merge_policy == "mergeable"
                    and cur.avg_font_size < 13
                    and nxt.avg_font_size < 13
                    and min(cur.bbox.height, nxt.bbox.height) < 18):
                    # Merge: extend cur's bbox and text to include nxt
                    merged_bbox = pymupdf.Rect(
                        min(cur.bbox.x0, nxt.bbox.x0),
                        cur.bbox.y0,
                        max(cur.bbox.x1, nxt.bbox.x1),
                        nxt.bbox.y1,
                    )
                    cur.full_text = cur.full_text.rstrip() + ' ' + nxt.full_text.lstrip()
                    cur.bbox = merged_bbox
                    # Merge block_dict lines so avg_font_size property works
                    cur_lines = cur.block_dict.get("lines", [])
                    nxt_lines = nxt.block_dict.get("lines", [])
                    cur.block_dict["lines"] = cur_lines + nxt_lines
                    cur.block_dict["bbox"] = tuple(merged_bbox)
                    # Recalculate math ratio
                    cur._math_ratio = cur._calc_math_ratio()
                    cur.semantics.column_scope = _get_block_column_scope(cur.bbox, layout)
                    # Merge formula clusters if present
                    cur_clusters = getattr(cur, '_formula_clusters', None) or []
                    nxt_clusters = getattr(nxt, '_formula_clusters', None) or []
                    if cur_clusters or nxt_clusters:
                        cur._formula_clusters = cur_clusters + nxt_clusters
                    # Don't advance i — try to merge more blocks into cur
                    all_blocks[i + 1] = cur
                    i += 1
                    continue
            merged.append(cur)
            i += 1
        all_blocks = merged

    return all_blocks


def _clean_translation(text: str, has_formulas: bool = False) -> str:
    """Remove residual Markdown markup, extra newlines, and unwanted CJK spaces from translation.
    If has_formulas is False, also strip any leaked <<Fn>> markers."""
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'_(.+?)_', r'\1', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    text = text.replace('\n', ' ')
    text = re.sub(r'\s{2,}', ' ', text)
    cjk = r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]'
    text = re.sub(rf'({cjk})\s+({cjk})', r'\1\2', text)
    text = re.sub(rf'({cjk})\s+({cjk})', r'\1\2', text)
    # Strip leaked formula markers when no formula clusters are available
    if not has_formulas:
        text = re.sub(r'<<F\d+>>', '', text)
    return text.strip()


TARGET_FONTSIZE = 10.5
LINE_HEIGHT = 1.25

_CJK_FONT = None
_LAT_FONT = None


def _get_fonts():
    global _CJK_FONT, _LAT_FONT
    if _CJK_FONT is None:
        _CJK_FONT = pymupdf.Font('china-ss')
        _LAT_FONT = pymupdf.Font('helv')
    return _CJK_FONT, _LAT_FONT


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or
            0x3000 <= cp <= 0x303F or
            0xFF00 <= cp <= 0xFFEF or
            0x2E80 <= cp <= 0x2EFF or
            0x3400 <= cp <= 0x4DBF or
            0xF900 <= cp <= 0xFAFF)


def _split_runs(text: str) -> list[tuple[str, bool]]:
    """Split text into [(segment, is_cjk), ...], merging adjacent characters of the same type."""
    if not text:
        return []
    runs = []
    cur = text[0]
    cur_cjk = _is_cjk_char(text[0])
    for ch in text[1:]:
        ch_cjk = _is_cjk_char(ch)
        if ch_cjk != cur_cjk:
            runs.append((cur, cur_cjk))
            cur = ''
            cur_cjk = ch_cjk
        cur += ch
    if cur:
        runs.append((cur, cur_cjk))
    return runs


def _find_fit_chars(text: str, avail: float, font, fontsize: float, is_cjk: bool) -> int:
    """Binary search for max chars that fit in avail width. Latin text prefers word-boundary breaks."""
    if not is_cjk:
        words = text.split(' ')
        fit = ''
        for word in words:
            test = (fit + ' ' + word) if fit else word
            if font.text_length(test, fontsize=fontsize) > avail:
                break
            fit = test
        if fit:
            return len(fit)

    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.text_length(text[:mid], fontsize=fontsize) <= avail:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _mixed_textbox(page, rect, text: str, fontsize: float,
                   lineheight: float = LINE_HEIGHT, color=(0, 0, 0)) -> float:
    """
    Mixed-font textbox: CJK uses china-ss (Song), Latin uses helv (Helvetica).
    Returns >= 0 for remaining space, < 0 for overflow.
    """
    cjk_font, lat_font = _get_fonts()
    tw = pymupdf.TextWriter(page.rect, color=color)

    x = rect.x0
    y = rect.y0 + fontsize
    lh = fontsize * lineheight
    max_x = rect.x1

    runs = _split_runs(text)

    for run_text, is_cjk in runs:
        font = cjk_font if is_cjk else lat_font
        remaining = run_text

        while remaining:
            avail = max_x - x
            run_w = font.text_length(remaining, fontsize=fontsize)

            if run_w <= avail:
                tw.append(pymupdf.Point(x, y), remaining, font=font, fontsize=fontsize)
                x += run_w
                break

            fit_n = _find_fit_chars(remaining, avail, font, fontsize, is_cjk)

            if fit_n > 0:
                tw.append(pymupdf.Point(x, y), remaining[:fit_n], font=font, fontsize=fontsize)
                remaining = remaining[fit_n:]
                if not is_cjk:
                    remaining = remaining.lstrip(' ')
            elif x > rect.x0 + 1:
                pass
            else:
                tw.append(pymupdf.Point(x, y), remaining[0], font=font, fontsize=fontsize)
                remaining = remaining[1:]

            x = rect.x0
            y += lh
            if y > rect.y1:
                tw.write_text(page)
                return -(y - rect.y1)

    tw.write_text(page)
    return rect.y1 - y


def _extract_pdf_fonts(doc: pymupdf.Document) -> dict:
    """Extract all embedded fonts (math + body) from the PDF, returning {basefont_name: pymupdf.Font}."""
    cache = {}
    for page_idx in range(len(doc)):
        for f in doc[page_idx].get_fonts():
            xref, ext, font_type, basefont, name, encoding = f
            if basefont in cache:
                continue
            try:
                _, _, _, content = doc.extract_font(xref)[:4]
                if content:
                    cache[basefont] = pymupdf.Font(fontbuffer=content)
            except Exception:
                pass
    return cache


def _resolve_font(font_name: str, math_font_cache: dict, fallback):
    """Look up Font object by span font name from cache.
    Only uses extracted fonts for math fonts; non-math fonts (e.g. Nimbus/Times/Arial for subscript text)
    fall back to standard Latin font, since PDF subset font character encodings may be incorrect.
    """
    is_math = any(mf in font_name for mf in MATH_FONTS)
    is_noto = 'NotoSerif' in font_name or 'Noto' in font_name
    if not is_math and not is_noto:
        return fallback
    for full_name, font_obj in math_font_cache.items():
        base = full_name.split('+', 1)[-1] if '+' in full_name else full_name
        if font_name == base or font_name == full_name:
            return font_obj
    return fallback


def _calc_formula_width(cluster: dict, scale: float) -> float:
    """Calculate the scaled width of a formula cluster based on actual span widths."""
    if not cluster.get("spans"):
        return 0
    spans = cluster["spans"]
    x0 = spans[0]["bbox"].x0
    x1 = max(s["bbox"].x1 for s in spans)
    return (x1 - x0) * scale


def _mixed_textbox_with_formulas(page, rect, text: str, fontsize: float,
                                 formula_clusters: list,
                                 math_font_cache: dict,
                                 lineheight: float = LINE_HEIGHT,
                                 color=(0, 0, 0)) -> float:
    """
    Mixed-font textbox with vector formula rendering.
    <<Fn>> markers in text are replaced with vector formulas rendered using original math fonts.
    Uses span y1 (bottom) to align with text baseline, ensuring formula-CJK baseline consistency.
    Returns >= 0 for remaining space, < 0 for overflow.
    """
    cjk_font, lat_font = _get_fonts()
    tw = pymupdf.TextWriter(page.rect, color=color)

    THIN_SPACE = fontsize * 0.15

    x = rect.x0
    y = rect.y0 + fontsize
    lh = fontsize * lineheight
    max_x = rect.x1

    # Track the maximum rendered height on the current line (formulas with
    # superscripts / subscripts can be taller than the normal line height).
    cur_line_height = lh

    # Pre-scan: calculate the maximum formula height across all clusters
    # to determine if we need a globally larger line height.
    max_formula_h = 0
    for cluster in formula_clusters:
        spans_c = cluster.get("spans", [])
        if not spans_c:
            continue
        main_size_c = max(s["size"] for s in spans_c)
        scale_c = fontsize / main_size_c
        all_y0_c = min(s["bbox"].y0 for s in spans_c)
        all_y1_c = max(s["bbox"].y1 for s in spans_c)
        max_formula_h = max(max_formula_h, (all_y1_c - all_y0_c) * scale_c)

    # If any formula cluster is taller than the normal line height,
    # use a globally increased line height for ALL lines in this block.
    if max_formula_h > lh * 0.85:
        lh = max(lh, max_formula_h + fontsize * 0.2)
        cur_line_height = lh

    segments = re.split(r'(<<F\d+>>)', text)

    for seg in segments:
        fm = re.match(r'<<F(\d+)>>', seg)
        if fm:
            idx = int(fm.group(1))
            if idx >= len(formula_clusters):
                continue
            cluster = formula_clusters[idx]
            spans = cluster.get("spans", [])
            if not spans:
                continue

            main_size = max(s["size"] for s in spans)
            scale = fontsize / main_size
            formula_w = _calc_formula_width(cluster, scale)

            total_w = THIN_SPACE + formula_w + THIN_SPACE
            if x + total_w > max_x and x > rect.x0 + 1:
                x = rect.x0
                y += cur_line_height
                cur_line_height = lh
                if y > rect.y1:
                    break

            x += THIN_SPACE

            ref_x0 = spans[0]["bbox"].x0
            main_spans = [s for s in spans if s["size"] >= main_size - 0.5]
            ref_y1 = max(s["bbox"].y1 for s in main_spans)

            # Calculate the actual rendered height of this formula cluster
            all_y0 = min(s["bbox"].y0 for s in spans)
            all_y1 = max(s["bbox"].y1 for s in spans)
            formula_render_h = (all_y1 - all_y0) * scale
            # The formula extends above and below the baseline; ensure the
            # current line height accounts for the full extent.
            cur_line_height = max(cur_line_height, formula_render_h + fontsize * 0.15)

            prev_right = x
            rightmost = x

            for si, sp in enumerate(spans):
                sp_font = _resolve_font(sp["font"], math_font_cache, lat_font)
                sp_size = sp["size"] * scale
                dx = (sp["bbox"].x0 - ref_x0) * scale
                dy_baseline = (sp["bbox"].y1 - ref_y1) * scale

                render_x = x + dx

                is_stacked = False
                if si > 0:
                    prev_sp = spans[si - 1]
                    orig_overlap = prev_sp["bbox"].x1 - sp["bbox"].x0
                    narrower = min(prev_sp["bbox"].width, sp["bbox"].width)
                    if narrower > 0 and orig_overlap > narrower * 0.3:
                        is_stacked = True

                if not is_stacked:
                    render_x = max(render_x, prev_right)

                try:
                    tw.append(pymupdf.Point(render_x, y + dy_baseline),
                              sp["text"], font=sp_font, fontsize=sp_size)
                except Exception:
                    tw.append(pymupdf.Point(render_x, y + dy_baseline),
                              sp["text"], font=lat_font, fontsize=sp_size)

                sp_w = sp_font.text_length(sp["text"], fontsize=sp_size)
                if not is_stacked:
                    prev_right = render_x + sp_w
                rightmost = max(rightmost, render_x + sp_w)

            x = rightmost + THIN_SPACE
            continue

        runs = _split_runs(seg)
        for run_text, is_cjk in runs:
            font = cjk_font if is_cjk else lat_font
            remaining = run_text

            while remaining:
                avail = max_x - x
                run_w = font.text_length(remaining, fontsize=fontsize)

                if run_w <= avail:
                    tw.append(pymupdf.Point(x, y), remaining, font=font, fontsize=fontsize)
                    x += run_w
                    break

                fit_n = _find_fit_chars(remaining, avail, font, fontsize, is_cjk)
                if fit_n > 0:
                    tw.append(pymupdf.Point(x, y), remaining[:fit_n], font=font, fontsize=fontsize)
                    remaining = remaining[fit_n:]
                    if not is_cjk:
                        remaining = remaining.lstrip(' ')
                elif x > rect.x0 + 1:
                    pass
                else:
                    tw.append(pymupdf.Point(x, y), remaining[0], font=font, fontsize=fontsize)
                    remaining = remaining[1:]

                x = rect.x0
                y += cur_line_height
                cur_line_height = lh  # reset for new line
                if y > rect.y1:
                    tw.write_text(page)
                    return -(y - rect.y1)

    tw.write_text(page)
    return rect.y1 - y


def _mixed_text_fits(rect, text: str, fontsize: float,
                     lineheight: float = LINE_HEIGHT) -> bool:
    """Check if mixed-font text fits within rect without actual rendering."""
    cjk_font, lat_font = _get_fonts()

    x = rect.x0
    y = rect.y0 + fontsize
    lh = fontsize * lineheight
    max_x = rect.x1

    for run_text, is_cjk in _split_runs(text):
        font = cjk_font if is_cjk else lat_font
        remaining = run_text

        while remaining:
            avail = max_x - x
            if font.text_length(remaining, fontsize=fontsize) <= avail:
                x += font.text_length(remaining, fontsize=fontsize)
                break

            fit_n = _find_fit_chars(remaining, avail, font, fontsize, is_cjk)
            if fit_n > 0:
                remaining = remaining[fit_n:]
                if not is_cjk:
                    remaining = remaining.lstrip(' ')
            elif x > rect.x0 + 1:
                pass
            else:
                remaining = remaining[1:]

            x = rect.x0
            y += lh
            if y > rect.y1:
                return False
    return True


def _fit_fontsize(text: str, rect: pymupdf.Rect,
                  max_size: float, min_size: float = 8.0) -> float:
    """Binary search for the largest font size that fits mixed-font text within rect."""
    lo, hi = min_size, max_size
    best = lo
    for _ in range(20):
        if hi - lo < 0.05:
            break
        mid = (lo + hi) / 2
        if _mixed_text_fits(rect, text, mid):
            best = mid
            lo = mid
        else:
            hi = mid
    return best


def _get_column_bounds(bbox: pymupdf.Rect, siblings: list | None = None,
                       layout: PageLayout | None = None) -> tuple[float, float]:
    """Determine which column a bbox belongs to, returning (x0, x1).

    If *siblings* is provided (list of other TextBlock bboxes on the same page),
    we detect side-by-side blocks (y-overlapping but x-separated) and constrain
    the write width to avoid overwriting neighbours.
    """
    # Use layout-aware column boundaries
    if layout:
        LEFT_COL = layout.left_col
        RIGHT_COL = layout.right_col
        FULL_WIDTH = layout.full_width
        col_gap = layout.col_gap_center
    else:
        LEFT_COL = (50, 295)
        RIGHT_COL = (300, 545)
        FULL_WIDTH = (50, 545)
        col_gap = 297.5

    spans_both = bbox.x0 < col_gap - 20 and bbox.x1 > col_gap + 20
    safe_gap_pad = 8.0 if (layout and layout.is_two_column) else 0.0

    def clamp_bounds(x0: float, x1: float) -> tuple[float, float]:
        if not (layout and layout.is_two_column) or spans_both:
            return (x0, x1)
        cx = (bbox.x0 + bbox.x1) / 2
        if cx < col_gap:
            x0 = max(x0, LEFT_COL[0])
            x1 = min(x1, col_gap - safe_gap_pad)
            if x1 <= x0 + 20:
                x0, x1 = LEFT_COL[0], min(LEFT_COL[1], col_gap - safe_gap_pad)
            return (x0, x1)
        x0 = max(x0, col_gap + safe_gap_pad)
        x1 = min(x1, RIGHT_COL[1])
        if x1 <= x0 + 20:
            x0, x1 = max(RIGHT_COL[0], col_gap + safe_gap_pad), RIGHT_COL[1]
        return (x0, x1)

    # Check for side-by-side neighbours first
    if siblings:
        for sib in siblings:
            # y-overlap check
            y_overlap = min(bbox.y1, sib.y1) - max(bbox.y0, sib.y0)
            if y_overlap < 5:
                continue
            # x-separation check: they don't overlap in x
            if sib.x0 > bbox.x1 - 5:
                # sibling is to the right → constrain our x1
                return clamp_bounds(max(LEFT_COL[0], bbox.x0 - 8), sib.x0 - 4)
            if sib.x1 < bbox.x0 + 5:
                # sibling is to the left → constrain our x0
                return clamp_bounds(sib.x1 + 4, min(RIGHT_COL[1], bbox.x1 + 8))

    # Fallback: standard column detection
    if layout and layout.is_two_column:
        if spans_both:
            return FULL_WIDTH
        cx = (bbox.x0 + bbox.x1) / 2
        if cx < col_gap:
            return clamp_bounds(*LEFT_COL)
        return clamp_bounds(*RIGHT_COL)
    else:
        # Single column
        if bbox.x0 < col_gap - 20 and bbox.x1 > col_gap + 20:
            return FULL_WIDTH
        cx = (bbox.x0 + bbox.x1) / 2
        if cx < col_gap:
            return LEFT_COL
        return RIGHT_COL


def _detect_line_numbers(doc: pymupdf.Document) -> bool:
    """Detect if the PDF has line numbers (common in ICLR/NeurIPS anonymous templates).
    Line numbers are small-font digit blocks in the left margin, present on most pages."""
    line_num_pages = 0
    check_pages = min(5, len(doc))
    for page_idx in range(check_pages):
        page = doc[page_idx]
        raw_blocks = page.get_text("dict")["blocks"]
        margin_digit_blocks = 0
        for b in raw_blocks:
            if b["type"] != 0:
                continue
            bbox = pymupdf.Rect(b["bbox"])
            if bbox.x0 > 95 or bbox.width > 25:
                continue
            # Check if block contains only digits and newlines
            text = ""
            avg_size = 0
            n_spans = 0
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    text += span["text"]
                    avg_size += span["size"]
                    n_spans += 1
            if n_spans:
                avg_size /= n_spans
            text_clean = text.replace("\n", "").replace(" ", "")
            if text_clean.isdigit() and avg_size < 9.0 and len(text_clean) >= 3:
                margin_digit_blocks += 1
        if margin_digit_blocks >= 3:
            line_num_pages += 1
    return line_num_pages >= min(3, check_pages)


def _redact_line_numbers(doc: pymupdf.Document):
    """Remove line number blocks from all pages of the PDF."""
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        raw_blocks = page.get_text("dict")["blocks"]
        has_redact = False
        for b in raw_blocks:
            if b["type"] != 0:
                continue
            bbox = pymupdf.Rect(b["bbox"])
            if bbox.x0 > 95 or bbox.width > 25:
                continue
            text = ""
            avg_size = 0
            n_spans = 0
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    text += span["text"]
                    avg_size += span["size"]
                    n_spans += 1
            if n_spans:
                avg_size /= n_spans
            text_clean = text.replace("\n", "").replace(" ", "")
            if text_clean.isdigit() and avg_size < 9.0 and len(text_clean) >= 3:
                page.add_redact_annot(bbox, fill=(1, 1, 1))
                has_redact = True
        if has_redact:
            page.apply_redactions()


def _redact_headers_and_footnotes(doc: pymupdf.Document, layout: PageLayout | None = None):
    """Remove running headers and review footnotes that are not part of the paper body."""
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_rect = page.rect
        header_h = layout.header_height if layout else page_rect.height * 0.075
        raw_blocks = page.get_text("dict")["blocks"]
        has_redact = False

        for b in raw_blocks:
            if b["type"] != 0:
                continue

            bbox = pymupdf.Rect(b["bbox"])
            spans = [s for line in b.get("lines", []) for s in line.get("spans", [])]
            if not spans:
                continue

            text = "".join(s["text"] for s in spans).strip()
            if not text:
                continue
            text_single = re.sub(r'\s+', ' ', text).strip()
            avg_size = sum(s["size"] for s in spans) / len(spans)

            is_review_footnote = (
                page_idx == 0
                and bbox.y0 > page_rect.height * 0.90
                and avg_size <= 8.2
            )
            if is_review_footnote:
                page.add_redact_annot(bbox, fill=(1, 1, 1))
                has_redact = True
                continue

            if re.search(r'arXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?', text_single, re.IGNORECASE):
                if bbox.width < page_rect.width * 0.15 or bbox.x0 < page_rect.width * 0.08 or bbox.x1 > page_rect.width * 0.92:
                    page.add_redact_annot(bbox, fill=(1, 1, 1))
                    has_redact = True
                    continue

            if bbox.y1 <= header_h and avg_size <= 10.2 and bbox.width > page_rect.width * 0.32:
                if re.search(r'(IEEE|AUTHOR\s+et\s+al\.|VOL\.|NO\.|XXXX)', text_single, re.IGNORECASE):
                    page.add_redact_annot(bbox, fill=(1, 1, 1))
                    has_redact = True
                    continue
                if re.search(r'Under\s+review\s+as\s+a\s+conference\s+paper\s+at\s+ICLR', text_single, re.IGNORECASE):
                    page.add_redact_annot(bbox, fill=(1, 1, 1))
                    has_redact = True
                    continue
                if re.search(r'(Submitted\s+to\s+ICLR|ICLR\s+20\d{2})', text_single, re.IGNORECASE):
                    page.add_redact_annot(bbox, fill=(1, 1, 1))
                    has_redact = True
                    continue

        if has_redact:
            page.apply_redactions()


def _roman_to_int(s: str) -> int:
    s = s.upper().strip()
    values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    total = 0
    prev = 0
    for ch in reversed(s):
        val = values.get(ch, 0)
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total


def extract_figures_tables(input_path: str, output_dir: str, dpi: int = 300) -> list[str]:
    """
    Extract all figures and tables from a PDF as high-resolution PNG images.
    Naming: fig1.png, fig2.png, ..., table1.png, table2.png, ...
    Returns list of saved file paths.
    """
    import os

    doc = pymupdf.open(input_path)
    layout = detect_layout(doc)
    os.makedirs(output_dir, exist_ok=True)

    def _union_rect(a: pymupdf.Rect, b: pymupdf.Rect) -> pymupdf.Rect:
        return pymupdf.Rect(
            min(a.x0, b.x0), min(a.y0, b.y0),
            max(a.x1, b.x1), max(a.y1, b.y1)
        )

    def _x_overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
        return min(a.x1, b.x1) - max(a.x0, b.x0)

    def _same_column(rect: pymupdf.Rect, col_box: pymupdf.Rect) -> bool:
        overlap = _x_overlap(rect, col_box)
        return overlap > min(40, rect.width * 0.35) and overlap > 0

    def _get_column_box(page: pymupdf.Page, rect: pymupdf.Rect) -> tuple[pymupdf.Rect, str]:
        if layout and layout.is_two_column:
            if rect.x0 < layout.col_gap_center - 20 and rect.x1 > layout.col_gap_center + 20:
                x0, x1 = layout.full_width
                return pymupdf.Rect(x0, 0, x1, page.rect.height), 'full'
            cx = (rect.x0 + rect.x1) / 2
            if cx < layout.col_gap_center:
                x0, x1 = layout.left_col
                return pymupdf.Rect(x0, 0, x1, page.rect.height), 'L'
            x0, x1 = layout.right_col
            return pymupdf.Rect(x0, 0, x1, page.rect.height), 'R'

        x0, x1 = (layout.left_col if layout else (72, page.rect.width - 30))
        return pymupdf.Rect(x0, 0, x1, page.rect.height), 'full'

    def _extract_text_items(page: pymupdf.Page) -> list[dict]:
        items = []
        for b in page.get_text('dict')['blocks']:
            if b['type'] != 0:
                continue
            lines = b.get('lines', [])
            if not lines:
                continue
            spans = [s for line in lines for s in line.get('spans', [])]
            text_single = re.sub(
                r'\s+', ' ',
                ' '.join(''.join(s['text'] for s in line.get('spans', [])) for line in lines)
            ).strip()
            if not text_single:
                continue
            avg_fs = sum(s['size'] for s in spans) / len(spans) if spans else 0.0
            items.append({
                'rect': pymupdf.Rect(b['bbox']),
                'text': text_single,
                'avg_fs': avg_fs,
            })
        return items

    def _extend_caption_rect(text_items: list[dict], cap_rect: pymupdf.Rect,
                             col_box: pymupdf.Rect) -> pymupdf.Rect:
        extended = pymupdf.Rect(cap_rect)
        changed = True
        while changed:
            changed = False
            for item in text_items:
                text_single = item['text']
                rect = item['rect']
                if not text_single or _is_caption(text_single):
                    continue
                if not _same_column(rect, col_box):
                    continue
                gap = rect.y0 - extended.y1
                if gap < -2 or gap > 28:
                    continue
                if rect.height > 24 or len(text_single) > 160:
                    continue
                if item['avg_fs'] > 9.4 and not text_single.isupper():
                    continue
                if not re.search(r'\b[A-Za-z]{2,}\b', text_single):
                    continue
                extended = _union_rect(extended, rect)
                changed = True
        return extended

    def _cluster_above_caption(cap_rect: pymupdf.Rect, candidates: list[pymupdf.Rect]) -> pymupdf.Rect | None:
        pool = [pymupdf.Rect(r) for r in candidates if r.y1 <= cap_rect.y0 + 8]
        if not pool:
            return None

        seeds = [r for r in pool if 0 <= cap_rect.y0 - r.y1 <= 72]
        if not seeds:
            nearest = max(pool, key=lambda r: r.y1)
            seeds = [nearest]

        cluster = pymupdf.Rect(seeds[0])
        used = {id(seeds[0])}
        for r in seeds[1:]:
            cluster = _union_rect(cluster, r)
            used.add(id(r))

        changed = True
        while changed:
            changed = False
            band = pymupdf.Rect(cluster.x0 - 24, 0, cluster.x1 + 24, cluster.y0)
            for r in pool:
                if id(r) in used:
                    continue
                gap = cluster.y0 - r.y1
                if gap < -3 or gap > 42:
                    continue
                if _x_overlap(r, band) <= 10:
                    continue
                cluster = _union_rect(cluster, r)
                used.add(id(r))
                changed = True
        return cluster

    def _cluster_below_caption(cap_rect: pymupdf.Rect, candidates: list[pymupdf.Rect]) -> pymupdf.Rect | None:
        pool = [pymupdf.Rect(r) for r in candidates if r.y0 >= cap_rect.y0 - 2]
        if not pool:
            return None

        seeds = [r for r in pool if -3 <= r.y0 - cap_rect.y1 <= 42]
        if not seeds:
            return None

        cluster = pymupdf.Rect(seeds[0])
        used = {id(seeds[0])}
        for r in seeds[1:]:
            cluster = _union_rect(cluster, r)
            used.add(id(r))

        changed = True
        while changed:
            changed = False
            band = pymupdf.Rect(cluster.x0 - 20, 0, cluster.x1 + 20, cluster.y1)
            for r in pool:
                if id(r) in used:
                    continue
                gap = r.y0 - cluster.y1
                if gap < -3 or gap > 30:
                    continue
                if _x_overlap(r, band) <= 10:
                    continue
                cluster = _union_rect(cluster, r)
                used.add(id(r))
                changed = True
        return cluster

    def _select_table_region(cap_rect: pymupdf.Rect, col_box: pymupdf.Rect,
                             regions: list[pymupdf.Rect],
                             direction: str = 'both') -> pymupdf.Rect | None:
        """Find nearest table region relative to caption.
        direction: 'below' = only below caption, 'above' = only above, 'both' = either.
        """
        matches = []
        cap_cx = (cap_rect.x0 + cap_rect.x1) / 2
        for region in regions:
            if not _same_column(region, col_box):
                continue
            center_penalty = abs(((region.x0 + region.x1) / 2) - cap_cx)
            if region.y0 >= cap_rect.y0 - 8:
                gap = max(0.0, region.y0 - cap_rect.y1)
                if direction != 'above' and gap < 200:
                    matches.append((gap, center_penalty, region, 'below'))
            elif region.y1 <= cap_rect.y1 + 8:
                gap = max(0.0, cap_rect.y0 - region.y1)
                if direction != 'below' and gap < 60:
                    matches.append((gap + 5, center_penalty, region, 'above'))
        if not matches:
            return None
        matches.sort(key=lambda x: (x[0], x[1]))
        return matches[0][2]

    # ---- Step 1: find all caption blocks, with layout-aware column boxes ----
    captions = []  # (page_idx, kind, num, caption_rect, col_box, col_kind)
    text_items_by_page: dict[int, list[dict]] = {}
    for pi in range(len(doc)):
        page = doc[pi]
        text_items = _extract_text_items(page)
        text_items_by_page[pi] = text_items
        for item in text_items:
            text_single = item['text']
            if not _is_caption(text_single):
                continue
            fig_m = re.match(r'^\s*(?:Figure|Fig\.?)\s*(\d+)\b', text_single, re.IGNORECASE)
            tab_m = re.match(r'^\s*Table\s*((?:\d+|[IVXLCDM]+))(?=\s*[:\.]|\s*$|\s*[A-Z])', text_single, re.IGNORECASE)
            if not fig_m and not tab_m:
                continue
            kind = 'fig' if fig_m else 'table'
            raw_num = (fig_m or tab_m).group(1)
            num = int(raw_num) if raw_num.isdigit() else _roman_to_int(raw_num)
            col_box, col_kind = _get_column_box(page, item['rect'])
            cap_rect = _extend_caption_rect(text_items, item['rect'], col_box)
            captions.append((pi, kind, num, cap_rect, col_box, col_kind))

    # ---- Step 2: determine region for each figure/table ----
    saved = []
    mat = pymupdf.Matrix(dpi / 72, dpi / 72)
    header_cut = layout.header_height if layout else 45

    for idx, (pi, kind, num, cap_rect, col_box, col_kind) in enumerate(captions):
        page = doc[pi]
        pw, ph = page.rect.width, page.rect.height
        blocks_d = page.get_text('dict')['blocks']
        drawings = page.get_drawings()
        text_items = text_items_by_page[pi]
        table_regions = _detect_table_regions(page)

        same_page_lower_caps = [
            other_cap.y0 for j, (other_pi, _, _, other_cap, other_col_box, other_col_kind) in enumerate(captions)
            if j != idx and other_pi == pi and other_cap.y0 > cap_rect.y1
            and (col_kind == 'full' or other_col_kind == col_kind)
        ]
        next_cap_y = min(same_page_lower_caps) if same_page_lower_caps else ph - 12

        if kind == 'fig':
            visual_candidates: list[pymupdf.Rect] = []

            for d in drawings:
                dr = pymupdf.Rect(d['rect'])
                if dr.y0 < header_cut - 5 or dr.y1 > cap_rect.y0 + 8:
                    continue
                if not _same_column(dr, col_box):
                    continue
                if dr.width <= 8 and dr.height <= 8:
                    continue
                visual_candidates.append(dr)

            for b in blocks_d:
                rect = pymupdf.Rect(b['bbox'])
                if rect.y0 < header_cut - 5 or rect.y1 > cap_rect.y0 + 8:
                    continue
                if not _same_column(rect, col_box):
                    continue
                if b['type'] == 1:
                    visual_candidates.append(rect)
                elif b['type'] == 0:
                    text_single = re.sub(
                        r'\s+', ' ',
                        ' '.join(''.join(s['text'] for s in line.get('spans', [])) for line in b.get('lines', []))
                    ).strip()
                    spans = [s for line in b.get('lines', []) for s in line.get('spans', [])]
                    avg_fs = sum(s['size'] for s in spans) / len(spans) if spans else 0.0
                    if rect.width > col_box.width * 0.82 and len(text_single) > 120 and avg_fs >= 8.5:
                        continue
                    if rect.height > 28 and len(text_single) > 90:
                        continue
                    visual_candidates.append(rect)

            figure_cluster = _cluster_above_caption(cap_rect, visual_candidates)
            if figure_cluster is not None:
                top_y = max(figure_cluster.y0 - 4, 0)
            else:
                top_y = max(cap_rect.y0 - 180, 0)

            clip = pymupdf.Rect(
                max(col_box.x0 - 4, 0),
                top_y,
                min(col_box.x1 + 4, pw),
                min(cap_rect.y1 + 4, ph)
            )
        else:
            region = _select_table_region(cap_rect, col_box, table_regions, direction='both')

            # Cross-page fallback: if caption is near page bottom and no region found
            # on this page, check the NEXT page for table regions.
            cross_page = False
            cross_page_idx = -1
            if region is None and cap_rect.y1 > ph * 0.55:
                next_pi = pi + 1
                if next_pi < len(doc):
                    next_page = doc[next_pi]
                    next_regions = _detect_table_regions(next_page)
                    next_col_box, _ = _get_column_box(next_page, pymupdf.Rect(
                        col_box.x0, 0, col_box.x1, next_page.rect.height))
                    virtual_cap = pymupdf.Rect(cap_rect.x0, -20, cap_rect.x1, 0)
                    cross_region = _select_table_region(
                        virtual_cap, next_col_box, next_regions, direction='below')
                    if cross_region is not None:
                        region = cross_region
                        cross_page = True
                        cross_page_idx = next_pi

            if region is not None and not cross_page:
                is_above = region.y1 <= cap_rect.y0 + 8
                left = min(region.x0, cap_rect.x0)
                right = max(region.x1, cap_rect.x1)
                if is_above:
                    top = region.y0
                    bottom = cap_rect.y1
                else:
                    top = cap_rect.y0
                    bottom = region.y1
                for item in text_items:
                    rect = item['rect']
                    # Tighten expansion to the actual table region so appendix
                    # paragraphs right below the table are not clipped into the image.
                    if rect.y1 < region.y0 - 2 or rect.y0 > region.y1 + 2:
                        continue
                    if not _same_column(rect, col_box):
                        continue
                    left = min(left, rect.x0)
                    right = max(right, rect.x1)
                    top = min(top, rect.y0)
                    bottom = max(bottom, rect.y1)
                clip = pymupdf.Rect(
                    max(left - 6, 0),
                    max(top - 3, 0),
                    min(right + 6, pw),
                    min(bottom + 4, ph)
                )
            elif region is not None and cross_page:
                target_page = doc[cross_page_idx]
                tpw, tph = target_page.rect.width, target_page.rect.height
                next_text_items = text_items_by_page.get(cross_page_idx,
                                    _extract_text_items(target_page))
                left = region.x0
                right = region.x1
                bottom = region.y1
                for item in next_text_items:
                    rect = item['rect']
                    if rect.y1 < region.y0 - 4 or rect.y0 > region.y1 + 8:
                        continue
                    left = min(left, rect.x0)
                    right = max(right, rect.x1)
                    bottom = max(bottom, rect.y1)

                caption_clip = pymupdf.Rect(
                    max(col_box.x0 - 4, 0),
                    max(cap_rect.y0 - 3, 0),
                    min(col_box.x1 + 4, pw),
                    min(cap_rect.y1 + 4, ph)
                )
                table_clip = pymupdf.Rect(
                    max(left - 6, 0),
                    max(region.y0 - 3, 0),
                    min(right + 6, tpw),
                    min(bottom + 4, tph)
                )

                cap_pix = page.get_pixmap(matrix=mat, clip=caption_clip)
                tbl_pix = target_page.get_pixmap(matrix=mat, clip=table_clip)

                import io
                from PIL import Image as PILImage
                cap_img = PILImage.open(io.BytesIO(cap_pix.tobytes("png")))
                tbl_img = PILImage.open(io.BytesIO(tbl_pix.tobytes("png")))
                combined = PILImage.new('RGB',
                    (max(cap_img.width, tbl_img.width),
                     cap_img.height + tbl_img.height), (255, 255, 255))
                combined.paste(cap_img, (0, 0))
                combined.paste(tbl_img, (0, cap_img.height))

                filename = f'{kind}{num}.png'
                filepath = os.path.join(output_dir, filename)
                combined.save(filepath)
                saved.append(filepath)
                continue
            else:
                below_candidates: list[pymupdf.Rect] = []
                for item in text_items:
                    rect = item['rect']
                    if rect.y0 > next_cap_y or rect.y1 < cap_rect.y1 - 2:
                        continue
                    if _is_caption(item['text']) or not _same_column(rect, col_box):
                        continue
                    below_candidates.append(rect)
                for b in blocks_d:
                    rect = pymupdf.Rect(b['bbox'])
                    if rect.y0 > next_cap_y or rect.y1 < cap_rect.y1 - 2:
                        continue
                    if b['type'] == 1 and _same_column(rect, col_box):
                        below_candidates.append(rect)
                for d in drawings:
                    dr = pymupdf.Rect(d['rect'])
                    if dr.y0 > next_cap_y or dr.y1 < cap_rect.y1 - 2:
                        continue
                    if _same_column(dr, col_box) and (dr.width > 8 or dr.height > 8):
                        below_candidates.append(dr)

                table_cluster = _cluster_below_caption(cap_rect, below_candidates)
                bottom = table_cluster.y1 if table_cluster is not None else min(next_cap_y - 4, cap_rect.y1 + 160)
                clip = pymupdf.Rect(
                    max(col_box.x0 - 4, 0),
                    max(cap_rect.y0 - 3, 0),
                    min(col_box.x1 + 4, pw),
                    min(bottom + 4, ph)
                )

        # Render and save
        pix = page.get_pixmap(matrix=mat, clip=clip)
        filename = f'{kind}{num}.png'
        filepath = os.path.join(output_dir, filename)
        pix.save(filepath)
        saved.append(filepath)

    doc.close()
    return saved


def _preferred_fontsize_for_block(block: TextBlock, page_blocks: list[TextBlock],
                                  layout: PageLayout | None = None) -> tuple[str, float]:
    """Map semantic role to a stable render style before writeback."""
    is_title = block.avg_font_size >= 13 and block.page_idx == 0
    is_cap = block.semantics.role == "caption"
    is_cap_cont = _is_caption_continuation(block, page_blocks, layout=layout)

    if is_title:
        return "title", block.avg_font_size * 1.1
    if is_cap or is_cap_cont:
        return "caption", min(TARGET_FONTSIZE, max(7.2, block.avg_font_size * 0.95))
    if block.semantics.role == "heading":
        return "heading", min(max(block.avg_font_size, 9.2), 12.5)
    if layout and layout.is_two_column:
        return "body", min(TARGET_FONTSIZE, block.avg_font_size + 0.5)
    return "body", TARGET_FONTSIZE


def _build_writeback_plans(
    doc: pymupdf.Document,
    blocks: list[TextBlock],
    layout: PageLayout | None = None,
) -> tuple[dict[int, list[TextBlock]], dict[int, list[pymupdf.Rect]]]:
    """Prepare writeback plans before any redaction so render stage consumes geometry, not heuristics."""
    PAGE_MARGIN_BOTTOM = layout.margin_bottom if layout else 750
    pages: dict[int, list[TextBlock]] = {}
    formula_bboxes_by_page: dict[int, list[pymupdf.Rect]] = {}

    for block in blocks:
        if not block.translated:
            continue
        pages.setdefault(block.page_idx, []).append(block)
        adj = getattr(block, '_adjacent_formula_bbox', None)
        if adj is not None:
            formula_bboxes_by_page.setdefault(block.page_idx, []).append(adj)

    for page_idx, page_blocks in sorted(pages.items()):
        page = doc[page_idx]
        raw_all = page.get_text("dict")["blocks"]
        image_rects = [pymupdf.Rect(b["bbox"]) for b in raw_all if b["type"] == 1]
        all_page_bboxes = [pymupdf.Rect(b["bbox"]) for b in raw_all if b["type"] == 0]

        for i, block in enumerate(page_blocks):
            sibling_bboxes = [o.bbox for j, o in enumerate(page_blocks) if j != i]
            col_x0, col_x1 = _get_column_bounds(block.bbox, siblings=sibling_bboxes, layout=layout)
            max_y = PAGE_MARGIN_BOTTOM

            for j, other in enumerate(page_blocks):
                if i == j:
                    continue
                o_col_x0, _ = _get_column_bounds(other.bbox, siblings=sibling_bboxes, layout=layout)
                if abs(col_x0 - o_col_x0) < 20 and other.bbox.y0 > block.bbox.y0 + 5:
                    max_y = min(max_y, other.bbox.y0)

            for raw_bbox in all_page_bboxes:
                is_translated = any(
                    raw_bbox.y0 >= pb.bbox.y0 - 2 and raw_bbox.y1 <= pb.bbox.y1 + 2
                    and raw_bbox.x0 >= pb.bbox.x0 - 5 and raw_bbox.x1 <= pb.bbox.x1 + 5
                    for pb in page_blocks
                )
                if is_translated:
                    continue
                if raw_bbox.width < 20 or raw_bbox.height < 5:
                    continue
                r_col_x0, _ = _get_column_bounds(raw_bbox, layout=layout)
                if abs(col_x0 - r_col_x0) < 50 and raw_bbox.y0 > block.bbox.y0 + 5:
                    max_y = min(max_y, raw_bbox.y0 - 1)

            for img_r in image_rects:
                if img_r.width < 5 or img_r.height < 5:
                    continue
                i_col_x0, _ = _get_column_bounds(img_r, layout=layout)
                if abs(col_x0 - i_col_x0) < 50 and img_r.y0 > block.bbox.y0 + 5:
                    max_y = min(max_y, img_r.y0 - 2)

            adj_formula = getattr(block, '_adjacent_formula_bbox', None)
            if adj_formula is not None and adj_formula.y0 > block.bbox.y0:
                max_y = min(max_y, adj_formula.y0 - 1)

            style_kind, preferred_fontsize = _preferred_fontsize_for_block(block, page_blocks, layout=layout)
            effective_y0 = block.bbox.y0
            if block.semantics.role == "caption" or style_kind == "caption":
                target_rect = pymupdf.Rect(col_x0, effective_y0, col_x1, min(block.bbox.y1 + 15, max_y))
            else:
                target_rect = pymupdf.Rect(col_x0, effective_y0, col_x1, max_y)

            min_fontsize = max(4.8, min(6.5, max((target_rect.height - 0.3) / LINE_HEIGHT, 4.8)))
            block.writeback_plan = WritebackPlan(
                column_key="L",
                column_bounds=(col_x0, col_x1),
                target_rect=target_rect,
                max_y=max_y,
                style_kind=style_kind,
                preferred_fontsize=preferred_fontsize,
                min_fontsize=min_fontsize,
                preserve_formula_layout=bool(getattr(block, "_formula_clusters", None)),
            )

    return pages, formula_bboxes_by_page


def translate_pdf(
    input_path: str,
    output_path: str,
    blocks: list[TextBlock],
    layout: PageLayout | None = None,
):
    """
    Redact English text on the original PDF and write translated text.
    Mixed fonts: CJK -> Song, Latin -> Helvetica, avoiding fullwidth Latin characters.
    Paragraphs with inline formulas: vector-rendered using extracted math fonts, no rasterization.
    """
    doc = pymupdf.open(input_path)

    # ── Detect reference page range BEFORE any redaction ──
    ref_start_page: int | None = None
    ref_end_page: int | None = None  # exclusive

    for pi in range(len(doc)):
        page = doc[pi]
        raw_blocks = page.get_text("dict")["blocks"]
        for rb in raw_blocks:
            if rb["type"] != 0:
                continue
            text = "".join(
                s["text"] for l in rb.get("lines", []) for s in l.get("spans", [])
            ).strip()
            avg_fs = 0
            spans = [s for l in rb.get("lines", []) for s in l.get("spans", [])]
            if spans:
                avg_fs = sum(s["size"] for s in spans) / len(spans)
            if ref_start_page is None:
                if re.match(r"^References", text.replace("\n", " "), re.IGNORECASE) and avg_fs >= 8.5:
                    ref_start_page = pi
            elif ref_end_page is None:
                text_single = text.replace("\n", " ")
                if avg_fs >= 10:
                    if re.match(r"^(Appendix|Supplementary)", text_single, re.IGNORECASE):
                        ref_end_page = pi
                        break
                    if re.match(r"^[A-Z]\s*(APPENDIX|Appendix)", text_single):
                        ref_end_page = pi
                        break
                if re.match(r"^[A-Z]\.\s", text) and avg_fs >= 10:
                    ref_end_page = pi
                    break
        if ref_end_page is not None:
            break

    if ref_start_page is not None and ref_end_page is None:
        ref_end_page = len(doc)  # references go to the end

    # Detect and remove line numbers (ICLR/NeurIPS anonymous templates)
    if layout and layout.has_line_numbers:
        _redact_line_numbers(doc)
    elif not layout and _detect_line_numbers(doc):
        _redact_line_numbers(doc)

    # Remove running headers / review footnotes that should not appear in the translated paper
    _redact_headers_and_footnotes(doc, layout)

    math_font_cache = _extract_pdf_fonts(doc)
    pages, formula_bboxes_by_page = _build_writeback_plans(doc, blocks, layout=layout)

    for page_idx, page_blocks in sorted(pages.items()):
        page = doc[page_idx]

        
        for b in page_blocks:
            page.add_redact_annot(b.bbox, fill=(1, 1, 1))
        page.apply_redactions()

        # Track the bottom y of the last written block per column,
        # so we can push subsequent blocks down if they overlap.
        col_last_write_bottom: dict[str, float] = {}  # 'L' or 'R' -> y bottom

        for b in page_blocks:
            clusters = getattr(b, '_formula_clusters', None)
            translated = _clean_translation(b.translated, has_formulas=bool(clusters and '<<F' in b.translated))
            if not translated:
                continue

            is_title = b.avg_font_size >= 13 and b.page_idx == 0
            is_cap = _is_caption(b.full_text)
            is_cap_cont = _is_caption_continuation(b, page_blocks, layout=layout)
            fontsize = TARGET_FONTSIZE
            if is_title:
                fontsize = b.avg_font_size * 1.1
            elif is_cap or is_cap_cont:
                fontsize = min(TARGET_FONTSIZE, max(7.2, b.avg_font_size * 0.95))
            elif layout and layout.is_two_column:
                fontsize = min(TARGET_FONTSIZE, b.avg_font_size + 0.5)

            sibling_bboxes = [o.bbox for o in page_blocks if o is not b]
            col_x0, col_x1 = _get_column_bounds(b.bbox, siblings=sibling_bboxes, layout=layout)

            # Check if there's a preserved formula block just above this block
            # (from another block's split). If so, push y0 down to avoid overlap.
            effective_y0 = b.bbox.y0
            for fb in formula_bboxes_by_page.get(page_idx, []):
                # Formula is above and close to this block
                if fb.y1 > b.bbox.y0 - 5 and fb.y0 < b.bbox.y0:
                    effective_y0 = max(effective_y0, fb.y1 + 2)

            # Determine column key for overlap tracking
            col_key = 'L'
            if layout and layout.is_two_column:
                cx = (b.bbox.x0 + b.bbox.x1) / 2
                col_key = 'L' if cx < layout.col_gap_center else 'R'

            # If the previous block in the same column wrote below our y0,
            # push effective_y0 down to avoid overlap.
            prev_bottom = col_last_write_bottom.get(col_key, 0)
            if prev_bottom > effective_y0 + 0.5:
                effective_y0 = prev_bottom + 1.0

            if is_cap or is_cap_cont:
                write_rect = pymupdf.Rect(
                    col_x0, effective_y0,
                    col_x1, min(b.bbox.y1 + 15, b._max_y)
                )
            else:
                write_rect = pymupdf.Rect(
                    col_x0, effective_y0,
                    col_x1, b._max_y
                )

            # Never enlarge the write box into the next block. If space is tight,
            # shrink the font instead of extending y1, otherwise dual-column blocks
            # can visually overlap.
            box_limited_min = max(4.8, min(6.5, (write_rect.height - 0.3) / LINE_HEIGHT))
            if write_rect.height < fontsize * LINE_HEIGHT:
                fontsize = min(fontsize, max(4.8, (write_rect.height - 0.3) / LINE_HEIGHT))

            has_formulas = clusters and '<<F' in translated

            # Pre-check if text fits; if not, find a smaller font size first
            # to avoid writing overflowed text that can't be fully redacted.
            if not has_formulas:
                if not _mixed_text_fits(write_rect, translated, fontsize):
                    fontsize = _fit_fontsize(translated, write_rect,
                                             max_size=fontsize, min_size=box_limited_min)
            else:
                # For formula blocks, _mixed_text_fits doesn't account for formula width
                # or the extra line height needed for superscripts/subscripts.
                # Estimate the maximum formula cluster height to use a more conservative
                # line height in the estimation.
                max_fh = 0
                for cl in clusters:
                    cl_spans = cl.get("spans", [])
                    if not cl_spans:
                        continue
                    ms = max(s["size"] for s in cl_spans)
                    sc = fontsize / ms
                    ay0 = min(s["bbox"].y0 for s in cl_spans)
                    ay1 = max(s["bbox"].y1 for s in cl_spans)
                    max_fh = max(max_fh, (ay1 - ay0) * sc)

                effective_lh = fontsize * LINE_HEIGHT
                if max_fh > effective_lh * 0.85:
                    effective_lh = max(effective_lh, max_fh + fontsize * 0.2)

                est_chars = len(translated) + len(clusters) * 4
                char_w = fontsize * 0.55  # average char width
                chars_per_line = max(1, write_rect.width / char_w)
                est_lines = est_chars / chars_per_line
                est_height = est_lines * effective_lh
                if est_height > write_rect.height * 0.95:
                    # Need to shrink font
                    fontsize = _fit_fontsize(translated, write_rect,
                                             max_size=fontsize, min_size=box_limited_min)

            if has_formulas:
                rc = _mixed_textbox_with_formulas(
                    page, write_rect, translated, fontsize,
                    clusters, math_font_cache)
            else:
                rc = _mixed_textbox(page, write_rect, translated, fontsize)

            if rc < 0:
                fitted = _fit_fontsize(translated, write_rect,
                                       max_size=fontsize, min_size=6.5)
                page.add_redact_annot(write_rect, fill=(1, 1, 1))
                page.apply_redactions()
                if has_formulas:
                    _mixed_textbox_with_formulas(
                        page, write_rect, translated, fitted,
                        clusters, math_font_cache)
                else:
                    _mixed_textbox(page, write_rect, translated, fitted)

            # Track the actual bottom of the written content for overlap prevention.
            # If rc >= 0, the text fit; the bottom is write_rect.y1 - rc.
            # If rc < 0, we retried with a smaller font; assume it fills the rect.
            if rc >= 0:
                actual_bottom = write_rect.y1 - rc
            else:
                actual_bottom = write_rect.y1
            col_last_write_bottom[col_key] = max(
                col_last_write_bottom.get(col_key, 0), actual_bottom
            )

    # ── Delete reference pages using pre-detected range ──
    if ref_start_page is not None:
        for pi in range(ref_end_page - 1, ref_start_page - 1, -1):
            doc.delete_page(pi)

    doc.save(output_path, garbage=4, deflate=True)
    doc.close()

    return len(pages)
