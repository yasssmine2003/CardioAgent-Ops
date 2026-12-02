import json

import ingest
import retriever
from config import COLLECTION_NAME

CHUNKS = [
    {"chunk_id": "a_p1_c0", "source": "a.pdf", "page": 1,
     "text": "Echocardiography is recommended for a newly detected heart murmur"},
    {"chunk_id": "a_p2_c0", "source": "a.pdf", "page": 2,
     "text": "Clopidogrel should be stopped five days before elective surgery"},
    {"chunk_id": "b_p9_c0", "source": "b.pdf", "page": 9,
     "text": "Statins reduce cholesterol and cardiovascular events"},
]


def write_chunks(chunks):
    ingest.CHUNKS_FILE.write_text(json.dumps(chunks), encoding="utf-8")


def test_point_id_is_deterministic_and_unique():
    assert ingest.point_id(CHUNKS[0]) == ingest.point_id(dict(CHUNKS[0]))
    assert len({ingest.point_id(c) for c in CHUNKS}) == len(CHUNKS)


def test_ingest_indexes_every_chunk(fake_index):
    write_chunks(CHUNKS)
    ingest.main()
    assert fake_index.count(COLLECTION_NAME).count == len(CHUNKS)


def test_reingest_does_not_duplicate(fake_index):
    write_chunks(CHUNKS)
    ingest.main()
    ingest.main()
    assert fake_index.count(COLLECTION_NAME).count == len(CHUNKS)


def test_reingest_removes_chunks_that_no_longer_exist(fake_index):
    write_chunks(CHUNKS)
    ingest.main()
    write_chunks(CHUNKS[:1])
    ingest.main()
    assert fake_index.count(COLLECTION_NAME).count == 1


def run_with_skip_flag(monkeypatch):
    monkeypatch.setattr(ingest.sys, "argv", ["ingest.py", "--skip-if-indexed"])
    ingest.main()


def test_skip_if_indexed_skips_when_index_is_up_to_date(fake_index, monkeypatch, capsys):
    write_chunks(CHUNKS)
    ingest.main()
    capsys.readouterr()
    run_with_skip_flag(monkeypatch)
    assert "up to date" in capsys.readouterr().out
    assert fake_index.count(COLLECTION_NAME).count == len(CHUNKS)


def test_skip_if_indexed_reindexes_when_a_pdf_was_added(fake_index, monkeypatch, capsys):
    """The 'stale Docker volume' case: the index holds fewer documents than chunks.json."""
    write_chunks(CHUNKS[:2])
    ingest.main()
    write_chunks(CHUNKS)                          # a new PDF appeared
    capsys.readouterr()
    run_with_skip_flag(monkeypatch)
    assert "up to date" not in capsys.readouterr().out
    assert fake_index.count(COLLECTION_NAME).count == len(CHUNKS)


def test_skip_if_indexed_reindexes_when_text_changed(fake_index, monkeypatch):
    write_chunks(CHUNKS)
    ingest.main()
    new_text = "Completely different guideline wording"
    write_chunks([dict(CHUNKS[0], text=new_text)] + CHUNKS[1:])
    run_with_skip_flag(monkeypatch)
    texts = {p.payload["text"] for p in fake_index.scroll(COLLECTION_NAME, limit=10)[0]}
    assert new_text in texts
    assert CHUNKS[0]["text"] not in texts


def test_point_id_changes_with_text():
    assert ingest.point_id(CHUNKS[0]) != ingest.point_id(dict(CHUNKS[0], text="other"))


def test_index_is_current_false_on_empty_store(fake_index):
    assert ingest.index_is_current(fake_index, CHUNKS) is False


def test_missing_chunks_file_is_handled(fake_index, capsys):
    ingest.main()
    assert "Run extract_documents.py" in capsys.readouterr().out


def test_empty_chunks_file_is_handled(fake_index, capsys):
    write_chunks([])
    ingest.main()
    assert "empty" in capsys.readouterr().out


def test_search_returns_the_relevant_chunk_first(fake_index):
    write_chunks(CHUNKS)
    ingest.main()
    best = retriever.search("when to stop clopidogrel before surgery", top_k=2)[0]
    assert best["source"] == "a.pdf" and best["page"] == 2
    assert set(best) == {"text", "source", "page", "score"}


def test_search_respects_top_k_and_min_score(fake_index):
    write_chunks(CHUNKS)
    ingest.main()
    assert len(retriever.search("heart murmur", top_k=2)) == 2
    assert retriever.search("heart murmur", top_k=3, min_score=0.999) == []


def test_format_context_carries_citations():
    ctx = retriever.format_context([
        {"text": "Alpha", "source": "a.pdf", "page": 3, "score": 1.0},
        {"text": "Beta", "source": "b.pdf", "page": 8, "score": 0.9},
    ])
    assert ctx == "[a.pdf p.3] Alpha\n\n[b.pdf p.8] Beta"
