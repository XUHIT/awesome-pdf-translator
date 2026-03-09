"""
PDF parsing module: Convert PDF to structured Markdown (with image extraction) using pymupdf4llm,
then parse into content blocks.
"""

import os
import re
import pymupdf4llm


class ContentBlock:
    """Represents a single content block in the document."""

    def __init__(self, block_type: str, content: str, level: int = 0):
        self.block_type = block_type  # heading, paragraph, table, figure_caption, figure, reference, metadata, other
        self.content = content
        self.level = level
        self.translated = ""

    def __repr__(self):
        preview = self.content[:60].replace('\n', ' ')
        return f"Block({self.block_type}, lv={self.level}, '{preview}...')"


def extract_markdown(pdf_path: str, image_dir: str) -> str:
    """Convert PDF to Markdown text, extracting images to image_dir."""
    os.makedirs(image_dir, exist_ok=True)
    md_text = pymupdf4llm.to_markdown(
        pdf_path,
        write_images=True,
        image_path=image_dir,
        image_format="png",
        dpi=200,
    )
    return md_text


def _is_table_block(text: str) -> bool:
    lines = text.strip().split('\n')
    pipe_lines = sum(1 for l in lines if '|' in l)
    if pipe_lines >= 2:
        return True
    if text.count('✓') + text.count('✗') >= 4:
        return True
    return False


def _is_figure_caption(text: str) -> bool:
    stripped = text.strip()
    return bool(re.match(r'^[_*]*(Figure|Fig\.|Table|表|图)\s*\d+', stripped, re.IGNORECASE))


def _is_metadata(text: str) -> bool:
    patterns = [
        r'^\d+School\s+of\s',
        r'^\d+[A-Z][a-z]+\s+(University|Institute|Department)',
        r'^Correspondence\s+to',
        r'^_?Preprint',
        r'arXiv:\d+\.\d+',
        r'^_?<.*@.*>_?$',
    ]
    stripped = text.strip()
    for p in patterns:
        if re.search(p, stripped, re.IGNORECASE):
            return True
    return False


def _is_reference_start(text: str) -> bool:
    stripped = text.strip()
    return bool(re.match(r'^#{0,3}\s*\**References\**\s*$', stripped, re.IGNORECASE)) or stripped == 'References**'


def parse_markdown_to_blocks(md_text: str) -> list[ContentBlock]:
    """Parse Markdown text into a list of content blocks."""
    blocks = []
    in_references = False

    raw_blocks = re.split(r'\n{2,}', md_text)

    for raw in raw_blocks:
        text = raw.strip()
        if not text:
            continue

        
        if re.match(r'^!\[.*\]\(.*\)\s*$', text):
            blocks.append(ContentBlock("figure", text))
            continue

        
        if _is_reference_start(text):
            in_references = True
            blocks.append(ContentBlock("reference", text))
            continue

        if in_references:
            blocks.append(ContentBlock("reference", text))
            continue

        
        heading_match = re.match(r'^(#{1,6})\s+(.+)$', text, re.MULTILINE)
        if heading_match and len(text.split('\n')) <= 3:
            level = len(heading_match.group(1))
            blocks.append(ContentBlock("heading", text, level=level))
            continue

        
        if re.match(r'^\*\*(\d+[\.\s].+?)\*\*\s*$', text):
            blocks.append(ContentBlock("heading", text, level=2))
            continue

        
        if _is_table_block(text):
            blocks.append(ContentBlock("table", text))
            continue

        
        if _is_figure_caption(text):
            blocks.append(ContentBlock("figure_caption", text))
            continue

        
        if _is_metadata(text):
            blocks.append(ContentBlock("metadata", text))
            continue

        blocks.append(ContentBlock("paragraph", text))

    return blocks


def parse_pdf(pdf_path: str, image_dir: str = "") -> tuple[str, list[ContentBlock]]:
    """Parse a PDF file, returning (raw Markdown, list of content blocks)."""
    if not image_dir:
        out_dir = os.path.dirname(os.path.abspath(pdf_path))
        image_dir = os.path.join(out_dir, "images")

    md_text = extract_markdown(pdf_path, image_dir)
    blocks = parse_markdown_to_blocks(md_text)
    return md_text, blocks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <pdf_path>")
        sys.exit(1)

    md_text, blocks = parse_pdf(sys.argv[1])

    type_counts = {}
    for b in blocks:
        type_counts[b.block_type] = type_counts.get(b.block_type, 0) + 1

    print(f"Parsed {len(blocks)} content blocks:")
    for t, c in sorted(type_counts.items()):
        print(f"  {t}: {c}")
    print(f"\n--- First 15 blocks ---")
    for i, b in enumerate(blocks[:15]):
        content_preview = b.content[:120].replace('\n', '↵')
        print(f"[{i}] {b.block_type:16s} | {content_preview}")
