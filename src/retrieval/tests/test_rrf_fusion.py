import pytest
from langchain_core.documents import Document

from src.retrieval.retrievers.rrf_fusion import RRFFusion


def doc(cid, **meta):
    return Document(page_content=f"text {cid}", metadata={"chunk_id": cid, **meta})


def test_unweighted_matches_classic_rrf():
    a = [doc("1"), doc("2")]
    b = [doc("2"), doc("3")]
    out = RRFFusion(rrf_k=60).fuse([a, b])
    scores = {d.metadata["chunk_id"]: d.metadata["rrf_score"] for d in out}
    assert scores["2"] == pytest.approx(1 / 62 + 1 / 61)
    assert [d.metadata["chunk_id"] for d in out][0] == "2"


def test_duplicate_inside_one_list_counts_once():
    out = RRFFusion(rrf_k=60).fuse([[doc("1"), doc("1")]])
    assert len(out) == 1
    assert out[0].metadata["rrf_score"] == pytest.approx(1 / 61)


def test_weights_change_order_and_zero_disables():
    a = [doc("A")]
    b = [doc("B")]
    f = RRFFusion(rrf_k=60)
    assert f.fuse([a, b], weights=[1, 3])[0].metadata["chunk_id"] == "B"
    assert [d.metadata["chunk_id"] for d in f.fuse([a, b], weights=[1, 0])] == ["A"]


def test_bad_weights_rejected():
    f = RRFFusion(rrf_k=60)
    with pytest.raises(ValueError):
        f.fuse([[doc("1")]], weights=[1, 2])
    with pytest.raises(ValueError):
        f.fuse([[doc("1")]], weights=[-1])
    with pytest.raises(ValueError):
        RRFFusion(rrf_k=-1)


def test_metadata_from_all_three_sources_is_merged():
    v = [doc("1", source="a.pdf", from_vector=True, vector_rank=1, similarity_score=.9)]
    b = [doc("1", source="a.pdf", from_bm25=True, bm25_rank=2, bm25_score=3.0)]
    s = [doc("1", source="a.pdf", from_splade=True, splade_rank=3, splade_score=7.0)]
    out = RRFFusion(rrf_k=60).fuse([v, b, s])
    assert len(out) == 1
    m = out[0].metadata
    assert m["source"] == "a.pdf"
    assert (m["from_vector"], m["from_bm25"], m["from_splade"]) == (True, True, True)
    assert (m["vector_rank"], m["bm25_rank"], m["splade_rank"]) == (1, 2, 3)
    assert m["splade_score"] == 7.0
    assert m["rrf_score"] == pytest.approx(3 / 61)  # rank 1 in each list
