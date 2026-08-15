from ragbench.retrieve import reciprocal_rank_fusion


def test_rrf_combines_two_rankings_hand_computed():
    # doc 1 is #1 dense, #2 sparse; doc 2 is #2 dense, #1 sparse; doc 3 only in dense
    dense = [(1, 0.9), (2, 0.8), (3, 0.5)]
    sparse = [(2, 5.0), (1, 3.0)]
    k = 60

    fused = reciprocal_rank_fusion([dense, sparse], k=k)

    expected_scores = {
        1: 1 / (k + 1) + 1 / (k + 2),  # rank 1 in dense, rank 2 in sparse
        2: 1 / (k + 2) + 1 / (k + 1),  # rank 2 in dense, rank 1 in sparse
        3: 1 / (k + 3),  # only in dense, rank 3
    }
    fused_dict = dict(fused)
    for doc_id, expected in expected_scores.items():
        assert abs(fused_dict[doc_id] - expected) < 1e-9

    # doc 1 and doc 2 tie exactly -> tie-break by ascending chunk_id
    assert fused[0][0] == 1
    assert fused[1][0] == 2
    assert fused[2][0] == 3


def test_rrf_top_k_truncates():
    dense = [(1, 1.0), (2, 0.9), (3, 0.8)]
    sparse = [(3, 5.0), (2, 4.0), (1, 3.0)]
    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=2)
    assert len(fused) == 2


def test_rrf_handles_document_missing_from_one_ranking():
    dense = [(1, 1.0)]
    sparse: list[tuple[int, float]] = []
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    assert fused == [(1, 1 / 61)]


def test_rrf_empty_rankings():
    assert reciprocal_rank_fusion([[], []], k=60) == []
