from ragbench.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k_hand_computed():
    retrieved = [10, 20, 30, 40, 50]
    relevant = {20, 40, 99}  # 2 of 3 relevant docs are in top 5
    assert recall_at_k(retrieved, relevant, k=5) == 2 / 3
    assert recall_at_k(retrieved, relevant, k=2) == 1 / 3  # only 20 in top 2


def test_recall_at_k_empty_relevant_is_none_not_divide_by_zero():
    assert recall_at_k([1, 2, 3], set(), k=5) is None


def test_recall_at_k_perfect():
    assert recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0


def test_precision_at_k_hand_computed():
    retrieved = [10, 20, 30, 40, 50]
    relevant = {20, 40}
    assert precision_at_k(retrieved, relevant, k=5) == 2 / 5
    assert precision_at_k(retrieved, relevant, k=2) == 1 / 2  # only 20 in top 2


def test_precision_at_k_empty_retrieved():
    assert precision_at_k([], {1, 2}, k=5) == 0.0


def test_reciprocal_rank_hand_computed():
    assert reciprocal_rank([5, 10, 15], {15}) == 1 / 3
    assert reciprocal_rank([5, 10, 15], {5}) == 1.0
    assert reciprocal_rank([5, 10, 15], {99}) == 0.0
    assert reciprocal_rank([5, 10, 15], set()) == 0.0


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == 0.5
    assert mean_reciprocal_rank([]) == 0.0
