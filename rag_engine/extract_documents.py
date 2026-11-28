import json
from pathlib import Path

import pymupdf

from config import PDF_DIR, PROCESSED_DIR, PAGES_FILE


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract text and metadata from every PDF page."""
    pages = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            # Blocks come in reading order (column by column). sort=True would
            # re-sort by y-position and interleave two-column layouts.
            blocks = page.get_text("blocks")
            text = "\n".join(
                b[4].strip() for b in blocks if b[6] == 0 and b[4].strip()
            ).strip()

            if not text:
                continue

            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": text,
            })

    return pages


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in:", PDF_DIR)
        return

    all_pages = []

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        try:
            pages = extract_pdf(pdf_path)
        except Exception as exc:  # empty / corrupted / encrypted PDF
            print(f"  SKIPPED ({exc})")
            continue

        all_pages.extend(pages)
        print(f"  Extracted pages: {len(pages)}")

    with open(PAGES_FILE, "w", encoding="utf-8") as f:
        json.dump(all_pages, f, ensure_ascii=False, indent=2)

    print(f"\nTotal extracted pages: {len(all_pages)}")
    print(f"Saved to: {PAGES_FILE}")


if __name__ == "__main__":
    main()
