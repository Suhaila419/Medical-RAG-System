import logging

import pytest

from fakes import BrokenEncoder, FakeSpladeEncoder
from helpers import CORPUS, make_config, make_store
from src.retrieval.config import RetrievalConfig, RetrievalMode
from src.retrieval.evaluation import classify_gold_trace
from src.retrieval.query.query import Query
from src.retrieval.retriever import Retriever
from src.retrieval.retrievers.bm25_retriever import Bm25Retriever
from src.retrieval.retrievers.hybrid_retriever import HybridRetrievalError, HybridRetriever
from src.retrieval.retrievers.splade_encoder import SpladeError
from src.retrieval.retrievers.splade_retriever import SpladeRetriever
from src.retrieval.retrievers.vector_retriever import VectorRetriever


class FakeRerankerModel:
    """Scores by shared words with the query (stands in for the CrossEncoder)."""
    def predict(self, pairs, **kwargs):
        return [len(set(q.lower().split()) & set(d.lower().split())) for q, d in pairs]


def q(text):
    return Query(original_query=text, normalized_query=text)


def run(retriever, text, mode=None, debug=True):
    fn = retriever.retrieval_pipeline_debug if debug else retriever.retrieval_pipeline
    out = fn(query=Query(original_query=text), reranker_model=FakeRerankerModel(),
             decomposition=False, mode=mode)
    return out


# ---------------------------------------------------------------- hybrid ----
class Stub:
    def __init__(self, docs=None, exc=None):
        self.docs, self.exc, self.calls = docs or [], exc, []
    def retrieve(self, query, k=None):
        self.calls.append((query, k))
        if self.exc:
            raise self.exc
        return self.docs


def D(cid, **m):
    from langchain_core.documents import Document
    return Document(page_content=f"t{cid}", metadata={"chunk_id": cid, **m})


def test_three_way_fusion_merges_duplicates_and_keeps_provenance():
    v = Stub([D("1", from_vector=True, source="a"), D("2")])
    b = Stub([D("1", from_bm25=True), D("3")])
    s = Stub([D("1", from_splade=True), D("2", from_splade=True)])
    h = HybridRetriever(v, b, top_k=10, rrf_k=60, vector_k=7, bm25_k=8,
                        splade_retriever=s, splade_k=9)
    trace = {"timings": {}, "stages": {}, "candidate_funnel": {}}
    out = h.retrieve(q("x"), trace)
    ids = [d.metadata["chunk_id"] for d in out]
    assert ids == ["1", "2", "3"] and len(set(ids)) == 3
    top = out[0].metadata
    assert top["from_vector"] and top["from_bm25"] and top["from_splade"] and top["source"] == "a"
    assert (v.calls[0][1], b.calls[0][1], s.calls[0][1]) == (7, 8, 9)
    assert trace["active_methods"] == ["vector", "bm25", "splade"]
    assert trace["candidate_funnel"]["splade"] == 2 and "splade_search_ms" in trace["timings"]


def test_legacy_two_way_construction_still_works():
    h = HybridRetriever(Stub([D("1")]), Stub([D("2")]), 5, 60, 3, 3, False)
    assert {d.metadata["chunk_id"] for d in h.retrieve(q("x"))} == {"1", "2"}


def test_weights_and_zero_weight():
    v, b, s = Stub([D("V")]), Stub([D("B")]), Stub([D("S")])
    h = HybridRetriever(v, b, splade_retriever=s, weights={"splade": 5})
    assert h.retrieve(q("x"))[0].metadata["chunk_id"] == "S"
    h0 = HybridRetriever(v, b, splade_retriever=s, weights={"splade": 0})
    assert h0.active_methods == ["vector", "bm25"]
    with pytest.raises(ValueError):
        HybridRetriever(v, b, weights={"nope": 1})


@pytest.mark.parametrize("parallel", [False, True])
def test_failing_branch_is_skipped_unless_fail_fast(parallel, caplog):
    bad = Stub(exc=SpladeError("boom"))
    h = HybridRetriever(Stub([D("1")]), Stub([D("2")]), splade_retriever=bad,
                        parallel_retrieval=parallel)
    trace = {"timings": {}, "stages": {}, "candidate_funnel": {}}
    with caplog.at_level(logging.WARNING):
        out = h.retrieve(q("x"), trace)
    assert len(out) == 2 and "splade" in trace["branch_errors"]
    assert "splade" in caplog.text
    strict = HybridRetriever(Stub([D("1")]), Stub([D("2")]), splade_retriever=bad,
                             parallel_retrieval=parallel, fail_fast=True)
    with pytest.raises(SpladeError):
        strict.retrieve(q("x"))


def test_all_branches_failing_raises():
    h = HybridRetriever(Stub(exc=ValueError("a")), Stub(exc=ValueError("b")))
    with pytest.raises(HybridRetrievalError):
        h.retrieve(q("x"))


def test_parallel_matches_sequential_on_real_retrievers(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    mk = lambda par: HybridRetriever(
        VectorRetriever(store, 5), Bm25Retriever(store, 5),
        splade_retriever=SpladeRetriever(store, FakeSpladeEncoder(), k=5),
        parallel_retrieval=par)
    seq = [d.page_content for d in mk(False).retrieve(q("heart blood kidney"))]
    par = [d.page_content for d in mk(True).retrieve(q("heart blood kidney"))]
    assert seq == par and seq


# ---------------------------------------------------------------- config ----
def test_config_validation_and_parsing():
    assert make_config(retrieval_mode="SPLADE").retrieval_mode is RetrievalMode.SPLADE
    assert make_config(hybrid_methods="vector, splade").hybrid_methods == ("vector", "splade")
    for bad in (dict(retrieval_mode="dense"), dict(hybrid_methods="vector,foo"),
                dict(rrf_weights={"bm25": -1}), dict(rrf_weights={"x": 1}),
                dict(splade_candidate_k=0), dict(rrf_k=-5)):
        with pytest.raises(ValueError):
            make_config(**bad)


def test_from_settings_defaults_need_no_settings_changes():
    cfg = RetrievalConfig.from_settings()
    assert cfg.retrieval_mode is RetrievalMode.HYBRID
    assert cfg.hybrid_methods == ("vector", "bm25", "splade")
    assert cfg.rrf_weights == {"vector": 1.0, "bm25": 1.0, "splade": 1.0}


# ----------------------------------------------------------------- modes ----
@pytest.fixture
def store(tmp_path, monkeypatch):
    return make_store(tmp_path, monkeypatch)


def retriever(store, tmp_path, mode, encoder=None, **cfg):
    return Retriever(store, make_config(tmp_path, retrieval_mode=mode, **cfg),
                     splade_encoder=encoder or FakeSpladeEncoder())


@pytest.mark.parametrize("mode,flag", [("bm25", "from_bm25"), ("vector", "from_vector"),
                                       ("splade", "from_splade")])
def test_single_modes_use_only_their_method(store, tmp_path, mode, flag):
    r = retriever(store, tmp_path, mode)
    (docs,), _, (trace,) = run(r, "heart blood")
    assert docs and all(d.metadata.get(flag) for d in docs)
    other = {"from_bm25", "from_vector", "from_splade"} - {flag}
    assert not any(d.metadata.get(o) for d in docs for o in other)
    assert trace["retrieval_mode"] == mode and trace["active_methods"] == [mode]
    assert trace["stages"]["rrf"] == []
    assert all("rrf_score" not in d.metadata for d in docs)


def test_hybrid_mode_combines_all_three(store, tmp_path):
    r = retriever(store, tmp_path, "hybrid")
    (docs,), _, (trace,) = run(r, "heart blood")
    assert trace["active_methods"] == ["vector", "bm25", "splade"]
    assert all("rrf_score" in d.metadata for d in docs)
    assert any(d.metadata.get("from_splade") for d in docs)
    assert any(d.metadata.get("from_bm25") for d in docs)
    assert any(d.metadata.get("from_vector") for d in docs)
    assert all(d.metadata["source"] for d in docs)
    ids = [d.metadata["chunk_id"] for d in docs]
    assert len(ids) == len(set(ids))


def test_mode_override_per_call_and_lazy_construction(store, tmp_path):
    enc = FakeSpladeEncoder()
    r = retriever(store, tmp_path, "bm25", encoder=enc)
    assert "splade" not in r._components and enc.encoded_texts == 0   # not built
    run(r, "heart", mode="vector")
    assert "splade" not in r._components
    run(r, "heart", mode="splade")
    assert enc.encoded_texts == len(CORPUS)                           # built on demand
    (docs,), _ = run(r, "heart", mode="hybrid", debug=False)
    assert docs


def test_splade_only_surfaces_with_expansion(store, tmp_path):
    q_ = "kidney"                                  # chunk says "Renal", never "kidney"
    bm25 = run(retriever(store, tmp_path, "bm25"), q_)[0][0]
    splade = run(retriever(store, tmp_path, "splade"), q_)[0][0]
    assert not bm25
    assert "Renal" in splade[0].page_content


def test_hybrid_survives_splade_init_failure_but_splade_mode_does_not(store, tmp_path, caplog):
    class DeadEncoder(FakeSpladeEncoder):
        @property
        def signature(self):
            raise SpladeError("model could not be loaded")
    with caplog.at_level(logging.WARNING):
        r = retriever(store, tmp_path, "hybrid", encoder=DeadEncoder())
    assert "left out of fusion" in caplog.text
    (docs,), _, (trace,) = run(r, "heart blood")
    assert docs and trace["active_methods"] == ["vector", "bm25"]
    with pytest.raises(SpladeError):
        retriever(store, tmp_path, "splade", encoder=DeadEncoder())
    with pytest.raises(SpladeError):
        retriever(store, tmp_path, "hybrid", encoder=DeadEncoder(), hybrid_fail_fast=True)


def test_query_time_splade_failure_in_hybrid_is_reported_in_trace(store, tmp_path):
    r = retriever(store, tmp_path, "hybrid", encoder=BrokenEncoder())
    (docs,), _, (trace,) = run(r, "heart blood")
    assert docs and "splade" in trace["branch_errors"]
    with pytest.raises(SpladeError):
        run(retriever(store, tmp_path, "splade", encoder=BrokenEncoder()), "heart")


def test_configurable_fusion_through_retriever(store, tmp_path):
    only_bm25 = retriever(store, tmp_path, "hybrid",
                          rrf_weights={"vector": 0, "splade": 0})
    (_,), _, (trace,) = run(only_bm25, "heart blood")
    assert trace["active_methods"] == ["bm25"]


def test_refresh_splade_helper(store, tmp_path, monkeypatch):
    from helpers import add_rows
    r = retriever(store, tmp_path, "splade")
    add_rows(store, [("tb.pdf", "Tuberculosis needs antibiotics.")])
    assert r.refresh_splade()["added"] == 1


# ------------------------------------------------------------ evaluation ----
def test_failure_classification_is_mode_aware(store, tmp_path):
    for mode in ("bm25", "splade", "hybrid"):
        r = retriever(store, tmp_path, mode)
        (docs,), _, (trace,) = run(r, "heart blood")
        gold = [docs[0].metadata["chunk_id"]]
        result = classify_gold_trace(trace, gold)
        assert result["failure_category"] is None, mode
        if mode == "bm25":
            assert result["semantic_retrieval_failure"] is None      # didn't run
            assert result["lexical_retrieval_failure"] is False
        missing = classify_gold_trace(trace, ["does-not-exist"])
        assert missing["failure_category"] == "candidate_retrieval_failure"


def test_legacy_trace_without_new_keys_classifies_as_before():
    trace = {"stages": {"vector": [{"chunk_id": "g"}], "bm25": [], "rrf": [{"chunk_id": "g"}],
                        "after_dedup": [{"chunk_id": "g"}], "reranker_input": [{"chunk_id": "g"}],
                        "after_rerank": [{"chunk_id": "g"}], "after_threshold": [{"chunk_id": "g"}],
                        "final": [{"chunk_id": "g"}]}}
    out = classify_gold_trace(trace, ["g"])
    assert out["failure_category"] is None
    assert out["semantic_retrieval_failure"] is False and out["lexical_retrieval_failure"] is True
