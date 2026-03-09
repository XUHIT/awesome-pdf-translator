#!/usr/bin/env python3
"""
PDF Translator - Academic Paper PDF Translation Tool v3.1
Architecture: In-place text replacement on original PDF, preserving layout.
  PDF → Extract text blocks (with coordinates) → Translate → Redact originals → Write translations → Output PDF
  Also outputs a Markdown bilingual comparison file.
"""

import os
import sys
import argparse
import time

import pymupdf

from pdf_translator import extract_text_blocks, translate_pdf, extract_figures_tables, TextBlock, detect_layout
from translator import Translator


def build_markdown_from_blocks(blocks: list[TextBlock]) -> str:
    """Generate a bilingual Markdown comparison file from translated text blocks."""
    parts = []
    current_page = -1

    for b in blocks:
        if b.skip:
            continue

        if b.page_idx != current_page:
            current_page = b.page_idx
            parts.append(f"\n---\n\n**Page {current_page + 1}**\n")

        text = b.full_text.strip()
        if not text:
            continue

        is_heading = b.avg_font_size >= 11.5
        if is_heading:
            parts.append(f"### {text}")
        else:
            parts.append(text)

        if b.translated:
            parts.append(f"\n> {b.translated.strip()}")

    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(
        description="Academic PDF Translator - Layout-preserving paragraph-by-paragraph translation"
    )
    parser.add_argument("input_pdf", help="Input PDF file path")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory")
    parser.add_argument("--api-key", default=None, help="OpenAI API Key")
    parser.add_argument("--base-url", default=None, help="API Base URL")
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--target-lang", default="中文", help="Target language")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel translation threads")
    parser.add_argument("--skip-table", action="store_true", default=True)
    parser.add_argument("--skip-reference", action="store_true", default=True)
    parser.add_argument("--no-skip-table", action="store_true")
    parser.add_argument("--no-skip-reference", action="store_true")

    args = parser.parse_args()

    input_pdf = args.input_pdf
    if not os.path.exists(input_pdf):
        print(f"Error: file not found - {input_pdf}")
        sys.exit(1)

    project_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(project_dir, "translate_doc")
    os.makedirs(output_dir, exist_ok=True)

    filename = os.path.basename(input_pdf)
    base_name = os.path.splitext(filename)[0]
    output_md = os.path.join(output_dir, f"trans_{base_name}.md")
    output_pdf = os.path.join(output_dir, f"trans_{base_name}.pdf")

    skip_tables = args.skip_table and not args.no_skip_table
    skip_references = args.skip_reference and not args.no_skip_reference

    print("=" * 60)
    print("  PDF Translator v3.1 - Layout-preserving mode")
    print("=" * 60)
    print(f"  Input:           {input_pdf}")
    print(f"  Output:          {output_dir}")
    print(f"  Target lang:     {args.target_lang}")
    print(f"  Workers:         {args.workers}")
    print(f"  Skip tables: {skip_tables}  Skip references: {skip_references}")
    print("=" * 60)

    print("\n[1/3] Extracting PDF text blocks...")
    start = time.time()

    doc = pymupdf.open(input_pdf)
    layout = detect_layout(doc)
    print(f"  Layout: {layout}")
    blocks = extract_text_blocks(
        doc,
        skip_references=skip_references,
        skip_tables=skip_tables,
        layout=layout,
    )
    doc.close()

    parse_time = time.time() - start
    print(f"  Extraction done ({parse_time:.1f}s), {len(blocks)} text blocks to translate")

    page_counts = {}
    for b in blocks:
        page_counts[b.page_idx] = page_counts.get(b.page_idx, 0) + 1
    for pg, cnt in sorted(page_counts.items()):
        print(f"    Page {pg+1}: {cnt} blocks")

    print(f"\n[2/3] Translating {len(blocks)} text blocks in parallel...")
    start = time.time()

    try:
        translator = Translator(
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.model,
            target_lang=args.target_lang,
            max_workers=args.workers,
        )
    except ValueError as e:
        print(f"  Config error: {e}")
        sys.exit(1)

    
    formula_count = 0
    for b in blocks:
        if b.has_some_math and len(b.full_text) > 20:
            marked, clusters = b.get_marked_text()
            if clusters:
                b._formula_clusters = clusters
                b._marked_text = marked
                formula_count += 1
                continue
        b._formula_clusters = []
        b._marked_text = None
    if formula_count:
        print(f"  {formula_count} paragraphs contain inline formulas, preserving original rendering")

    total = len(blocks)
    completed = [0]

    def translate_block(b: TextBlock):
        text_to_send = b._marked_text if b._marked_text else b.full_text
        result = translator.translate_text(text_to_send)

        
        if b._formula_clusters:
            expected = [f"<<F{i}>>" for i in range(len(b._formula_clusters))]
            if not all(m in result for m in expected):
                result = translator.translate_text(text_to_send)
                if not all(m in result for m in expected):
                    result = translator.translate_text(b.full_text)
                    b._formula_clusters = []

        b.translated = result
        completed[0] += 1
        if completed[0] % 10 == 0 or completed[0] == total:
            print(f"    Progress: {completed[0]}/{total}")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(translate_block, b): b for b in blocks}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                b = futures[f]
                b.translated = ""
                print(f"    Translation failed: {e}")

    translate_time = time.time() - start
    translated_count = sum(1 for b in blocks if b.translated)
    print(f"  Translation done ({translate_time:.1f}s), {translated_count}/{total} blocks")

    print("\n[3/3] Generating output files...")
    start = time.time()

    
    md_content = build_markdown_from_blocks(blocks)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"  Markdown: {output_md}")

    
    try:
        pages_modified = translate_pdf(input_path=input_pdf, output_path=output_pdf, blocks=blocks, layout=layout)
        print(f"  PDF: {output_pdf} ({pages_modified} pages modified)")
    except Exception as e:
        print(f"  PDF generation failed: {e}")
        import traceback
        traceback.print_exc()

    
    try:
        fig_files = extract_figures_tables(input_path=input_pdf, output_dir=output_dir, dpi=300)
        if fig_files:
            print(f"  Extracted {len(fig_files)} figures/tables:")
            for f in fig_files:
                print(f"    {os.path.basename(f)}")
    except Exception as e:
        print(f"  Figure/table extraction failed: {e}")
        import traceback
        traceback.print_exc()

    gen_time = time.time() - start
    total_time = parse_time + translate_time + gen_time

    print(f"\n{'=' * 60}")
    print(f"  All done! Total time: {total_time:.1f}s")
    print(f"  Markdown: {output_md}")
    print(f"  PDF:      {output_pdf}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
