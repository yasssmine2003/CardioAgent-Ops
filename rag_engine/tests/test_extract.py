import json

import pymupdf

import extract_documents


def make_pdf(path, pages):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 100), text)
    doc.save(path)
    doc.close()


def test_extract_pdf_returns_text_with_page_numbers(tmp_path):
    pdf = tmp_path / "sample.pdf"
    make_pdf(pdf, ["Heart murmur on auscultation", "Echocardiography is recommended"])
    pages = extract_documents.extract_pdf(pdf)
    assert [p["page"] for p in pages] == [1, 2]
    assert pages[0]["source"] == "sample.pdf"
    assert "murmur" in pages[0]["text"]


def test_blank_pages_are_skipped(tmp_path):
    pdf = tmp_path / "blank.pdf"
    make_pdf(pdf, ["Text on first page", ""])
    assert len(extract_documents.extract_pdf(pdf)) == 1


def test_main_skips_corrupted_pdf(tmp_path, monkeypatch):
    (tmp_path / "bad.pdf").write_bytes(b"this is not a pdf")
    make_pdf(tmp_path / "good.pdf", ["Valid guideline text"])
    out = tmp_path / "pages.json"
    monkeypatch.setattr(extract_documents, "PDF_DIR", tmp_path)
    monkeypatch.setattr(extract_documents, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(extract_documents, "PAGES_FILE", out)
    extract_documents.main()
    pages = json.loads(out.read_text(encoding="utf-8"))
    assert {p["source"] for p in pages} == {"good.pdf"}


def test_main_without_pdfs_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(extract_documents, "PDF_DIR", tmp_path)
    monkeypatch.setattr(extract_documents, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(extract_documents, "PAGES_FILE", tmp_path / "pages.json")
    extract_documents.main()
    assert "No PDF files found" in capsys.readouterr().out
    assert not (tmp_path / "pages.json").exists()
