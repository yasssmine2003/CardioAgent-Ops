import json
import re
from pathlib import Path

from config import PAGES_FILE, CHUNKS_FILE, CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str) -> list[str]:
    """Split text into overlapping word chunks."""
    words = text.split()

    if not words:
        return []

    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

    return chunks


# Bibliography entries: DOIs, "2018;11:145-57", journal abbreviations...
CITATION_RE = re.compile(
    r"doi\.org|doi:\s*10\.|\b(?:19|20)\d{2};\s?\d+[:(]\d*|"
    r"\bEur Heart J\b|\bJ Am Coll Cardiol\b|\bN Engl J Med\b|\bLancet\b|"
    r"\bCirculation\b|\bJAMA\b|\bet al\b",
    re.IGNORECASE,
)

AUTHOR_RE = re.compile(r"\b[A-Z][a-zà-ÿ'-]+ [A-Z]{1,3}[,.](?=\s|$)")

# Authorship / legal / navigation boilerplate with no clinical content
BOILERPLATE_RE = re.compile(
    r"all rights reserved|copyright ©|authors of the \d{4}|task force members|"
    r"author/task force|supplementary data|permissions? to reproduce|"
    r"\bdisclaimer\b|conflicts? of interest|reviewers?:|"
    r"esc patient forum|www\.|https?://|"
    # cover pages / licences / course front matter (French documents)
    r"hal id|hal is a multi|creative commons|d[ée]claration de liens|"
    r"conflits d.int[ée]r[êe]ts|ann[ée]e universitaire|facult[ée] de m[ée]decine|"
    r"to cite this version|pr[ée]-requis",
    re.IGNORECASE,
)


def is_noise(text: str) -> bool:
    """True for reference lists, author lists, legal text, tiny fragments."""
    n_words = len(text.split())
    if n_words < 25:
        return True
    if text.count("....") >= 3:                 # table-of-contents leaders
        return True
    citations = len(CITATION_RE.findall(text))
    if citations / n_words * 100 >= 3:          # >=3 citation markers / 100 words
        return True
    # "Rognmo O, Mangner N, Linke A," style author lists (no DOI needed)
    if len(AUTHOR_RE.findall(text)) >= 5:
        return True
    return len(BOILERPLATE_RE.findall(text)) >= 2


def create_chunks(pages: list[dict]) -> list[dict]:
    """Create chunks while preserving PDF metadata."""
    all_chunks = []

    for page in pages:
        for index, chunk_text in enumerate(split_text(page["text"])):
            if is_noise(chunk_text):
                continue
            all_chunks.append({
                "chunk_id": f"{Path(page['source']).stem}_p{page['page']}_c{index}",
                "source": page["source"],
                "page": page["page"],
                "text": chunk_text,
            })

    return all_chunks


def main():
    if not PAGES_FILE.exists():
        print("Run extract_documents.py first.")
        return

    with open(PAGES_FILE, "r", encoding="utf-8") as f:
        pages = json.load(f)

    chunks = create_chunks(pages)

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Number of pages: {len(pages)}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Saved to: {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
