from chunk_documents import create_chunks, is_noise, split_text
from config import CHUNK_OVERLAP, CHUNK_SIZE


def words(n, prefix="word"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_split_text_empty():
    assert split_text("") == []
    assert split_text("   ") == []


def test_short_text_is_one_chunk():
    assert split_text(words(40)) == [words(40)]


def test_chunk_size_and_overlap():
    chunks = split_text(words(400))
    assert len(chunks) > 1
    assert all(len(c.split()) <= CHUNK_SIZE for c in chunks)
    first, second = chunks[0].split(), chunks[1].split()
    assert first[-CHUNK_OVERLAP:] == second[:CHUNK_OVERLAP]


def test_every_word_is_kept():
    text = words(400)
    rebuilt = []
    for i, chunk in enumerate(split_text(text)):
        w = chunk.split()
        rebuilt += w if i == 0 else w[CHUNK_OVERLAP:]
    assert " ".join(rebuilt) == text


def test_tiny_fragment_is_noise():
    assert is_noise("too short")


def test_table_of_contents_is_noise():
    assert is_noise("Introduction .... 3 Methods .... 5 Results .... 9 " + words(30))


def test_bibliography_is_noise():
    refs = " ".join(f"Smith J, et al. Eur Heart J 20{10 + i};3{i}:1-9. doi:10.1093/x{i}" for i in range(5))
    assert is_noise(refs)


def test_author_list_is_noise():
    authors = "Rognmo O, Mangner N, Linke A, Smith J, Jones K, Brown L, " + words(25)
    assert is_noise(authors)


def test_licence_boilerplate_is_noise():
    assert is_noise("Creative Commons licence. Year universitaire. Faculté de médecine. " + words(25))


def test_clinical_text_is_kept():
    text = ("Echocardiography is recommended in patients with a newly detected murmur "
            "and symptoms of heart failure to assess valve function. " + words(30))
    assert not is_noise(text)


def test_create_chunks_keeps_metadata_and_drops_noise():
    pages = [
        {"source": "guide.pdf", "page": 7, "text": words(200)},
        {"source": "guide.pdf", "page": 8, "text": "too short"},
    ]
    chunks = create_chunks(pages)
    assert len(chunks) == 2                       # 200 words -> two windows, page 8 dropped
    assert {c["page"] for c in chunks} == {7}
    assert chunks[0]["chunk_id"] == "guide_p7_c0"
    assert all(c["source"] == "guide.pdf" for c in chunks)
