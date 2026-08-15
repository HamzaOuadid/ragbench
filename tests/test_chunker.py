from ragbench.chunker import chunk_text


def test_empty_document_yields_no_chunks():
    assert chunk_text("", chunk_size=10, overlap=2) == []
    assert chunk_text("   \n  ", chunk_size=10, overlap=2) == []


def test_single_token_document_yields_one_chunk():
    chunks = chunk_text("hello", chunk_size=10, overlap=2)
    assert len(chunks) == 1
    assert chunks[0].text == "hello"
    assert chunks[0].token_count == 1
    assert chunks[0].position == 0


def test_document_larger_than_one_chunk_splits_with_overlap():
    text = " ".join(f"tok{i}" for i in range(25))
    chunks = chunk_text(text, chunk_size=10, overlap=3)
    assert len(chunks) > 1
    # step = chunk_size - overlap = 7 tokens between window starts
    assert chunks[0].text.split() == [f"tok{i}" for i in range(10)]
    assert chunks[1].text.split() == [f"tok{i}" for i in range(7, 17)]
    # last chunk must reach the end of the document
    assert chunks[-1].text.split()[-1] == "tok24"


def test_overlap_clamped_below_chunk_size():
    # overlap >= chunk_size would infinite-loop without clamping
    text = " ".join(f"tok{i}" for i in range(30))
    chunks = chunk_text(text, chunk_size=5, overlap=5)
    assert len(chunks) > 0
    assert chunks[-1].text.split()[-1] == "tok29"


def test_positions_are_sequential():
    text = " ".join(f"tok{i}" for i in range(40))
    chunks = chunk_text(text, chunk_size=10, overlap=2)
    assert [c.position for c in chunks] == list(range(len(chunks)))
