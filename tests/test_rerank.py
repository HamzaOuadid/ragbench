from ragbench.rerank import Reranker


def test_reranker_degrades_gracefully_when_model_unavailable():
    reranker = Reranker(model_name="this-model-definitely-does-not-exist/nope")
    hits = [(1, 0.5), (2, 0.9), (3, 0.1)]
    chunk_text_by_id = {1: "a", 2: "b", 3: "c"}

    result = reranker.rerank("query", hits, chunk_text_by_id, top_k=2)

    # Falls back to the original (unreranked) order, truncated to top_k,
    # rather than raising.
    assert result == hits[:2]
    assert reranker._unavailable is True


def test_reranker_empty_hits_returns_empty():
    reranker = Reranker(model_name="this-model-definitely-does-not-exist/nope")
    assert reranker.rerank("query", [], {}, top_k=5) == []


def test_reranker_reorders_by_relevance():
    reranker = Reranker()  # real cross-encoder model
    chunk_text_by_id = {
        1: "The Eiffel Tower is located in Paris, France.",
        2: "Bananas are a good source of potassium.",
    }
    # Retriever initially ranked the irrelevant chunk first.
    hits = [(2, 0.9), (1, 0.1)]
    result = reranker.rerank("Where is the Eiffel Tower?", hits, chunk_text_by_id, top_k=2)
    assert result[0][0] == 1  # cross-encoder should correct the ordering
