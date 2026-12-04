"""Metrics checked against values worked out by hand."""
import math

import pytest

from src.api.services.metrics import (
    average_metrics, compute_query_metrics, dedupe_ranked)


def m(ranked, rel, k):
    return compute_query_metrics(ranked, rel, k)


def test_hand_computed_example():
    # ranked: a(no) b(HIT) c(no) d(HIT) e(no); relevant = {b, d, z}; K=5
    r = m(["a", "b", "c", "d", "e"], ["b", "d", "z"], 5)
    assert r["precision_at_k"] == pytest.approx(2 / 5)
    assert r["recall_at_k"] == pytest.approx(2 / 3)
    assert r["f1_at_k"] == pytest.approx(2 * 0.4 * (2 / 3) / (0.4 + 2 / 3))
    assert r["mrr"] == pytest.approx(1 / 2)
    # AP = (1/2 + 2/4) / min(3, 5) = 1/3
    assert r["average_precision"] == pytest.approx(1 / 3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert r["ndcg_at_k"] == pytest.approx(dcg / idcg)
    assert r["hit_rate_at_k"] == 1.0


def test_perfect_ranking_scores_one():
    r = m(["x", "y", "q"], ["x", "y"], 2)
    assert r["precision_at_k"] == r["recall_at_k"] == r["f1_at_k"] == 1.0
    assert r["mrr"] == r["average_precision"] == r["ndcg_at_k"] == r["hit_rate_at_k"] == 1.0


def test_no_hits_scores_zero():
    r = m(["a", "b"], ["z"], 2)
    assert all(v == 0.0 for v in r.values())


def test_cutoff_ignores_hits_beyond_k():
    r = m(["a", "b", "HIT"], ["HIT"], 2)
    assert r["hit_rate_at_k"] == 0.0 and r["mrr"] == 0.0 and r["recall_at_k"] == 0.0
    assert m(["a", "b", "HIT"], ["HIT"], 3)["mrr"] == pytest.approx(1 / 3)


def test_short_list_is_penalised_by_k_in_precision():
    assert m(["HIT"], ["HIT"], 5)["precision_at_k"] == pytest.approx(1 / 5)
    assert m([], ["HIT"], 5)["precision_at_k"] == 0.0


def test_duplicates_collapse_and_none_never_hits():
    assert dedupe_ranked(["a", "a", None, "b", None, "a"]) == ["a", None, "b", None]
    r = m(["a", "a", "b"], ["a", "b"], 2)       # dup a collapses -> [a, b]
    assert r["precision_at_k"] == 1.0
    assert m([None, "HIT"], ["HIT"], 2)["mrr"] == pytest.approx(1 / 2)


def test_ndcg_normalised_when_more_relevant_than_k():
    # 3 relevant, K=2, both slots hit -> IDCG uses 2 slots -> NDCG = 1
    assert m(["a", "b"], ["a", "b", "c"], 2)["ndcg_at_k"] == pytest.approx(1.0)
    assert m(["a", "b"], ["a", "b", "c"], 2)["average_precision"] == pytest.approx(1.0)


def test_average_is_macro_mean_and_map_is_mean_ap():
    a = m(["h", "x"], ["h"], 2)    # AP 1.0
    b = m(["x", "h"], ["h"], 2)    # AP 0.5
    avg = average_metrics([a, b])
    assert avg["average_precision"] == pytest.approx(0.75)    # MAP
    assert avg["mrr"] == pytest.approx(0.75)
    assert avg["hit_rate_at_k"] == 1.0
    assert average_metrics([])["mrr"] == 0.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        m(["a"], [], 1)
    with pytest.raises(ValueError):
        m(["a"], ["a"], 0)
