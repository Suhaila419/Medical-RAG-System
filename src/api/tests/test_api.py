"""API tests: FastAPI TestClient + real ChromaDB + real Retriever/Reranker/RRF.

Only the neural models are faked (SPLADE encoder, cross-encoder, embeddings).
"""
import time

import pytest
from fastapi.testclient import TestClient

from fakes import BrokenEncoder, FakeSpladeEncoder
from helpers import CORPUS, make_config, make_store
from src.api.main import create_app
from src.api.services.retrieval_service import RetrievalService
from src.retrieval.query.query import Query
from src.retrieval.retriever import Retriever


class FakeRerankerModel:
    """Scores by word overlap with the query (stands in for the CrossEncoder)."""
    load_ms = 1.0
    def predict(self, pairs, **kwargs):
        return [len(set(q.lower().split()) & set(d.lower().split())) + 0.5
                for q, d in pairs]


def build_service(tmp_path, monkeypatch, encoder=None, **cfg):
    store = make_store(tmp_path, monkeypatch)
    retriever = Retriever(
        store, make_config(tmp_path, retrieval_mode="hybrid", **cfg),
        splade_encoder=encoder or FakeSpladeEncoder())
    service = RetrievalService(retriever, FakeRerankerModel(), store)
    service.warmup()
    return service


@pytest.fixture
def service(tmp_path, monkeypatch):
    return build_service(tmp_path, monkeypatch)


@pytest.fixture
def client(service):
    with TestClient(create_app(lambda: service)) as c:
        yield c


def chunk_ids(client):
    chunks = client.get("/corpus/chunks").json()["chunks"]
    return {c["preview"].split()[0]: c["chunk_id"] for c in chunks}, chunks


# ----------------------------------------------------------------- system ----
def test_root_lists_endpoints(client):
    body = client.get("/").json()
    paths = {e["path"] for e in body["endpoints"]}
    assert {"/health", "/retrieve", "/retrieve/debug", "/evaluate", "/evaluate/compare"} <= paths
    assert body["docs"] == "/docs"


def test_swagger_and_openapi_are_served(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/retrieve", "/retrieve/debug", "/evaluate", "/evaluate/compare",
            "/evaluate/configurations", "/health", "/corpus/chunks", "/"} <= set(schema["paths"])


def test_health_reports_components_and_limits(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["initialized"]
    assert body["retrieval_mode"] == "hybrid"
    assert body["components"]["vector_store"]["detail"]["chunks"] == len(CORPUS)
    assert body["components"]["bm25"]["detail"]["indexed_chunks"] == len(CORPUS)
    assert body["components"]["splade"]["detail"]["indexed_chunks"] == len(CORPUS)
    assert body["components"]["reranker"]["ok"] and body["limits"]["final_top_k"] == 10


def test_health_warns_when_bm25_is_stale(service, client):
    from helpers import add_rows
    add_rows(service.vector_store, [("new.pdf", "A brand new chunk.")])
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert any("BM25" in w for w in body["warnings"])


def test_startup_failure_keeps_app_up_and_explains(tmp_path):
    def boom():
        raise RuntimeError("model download failed")
    with TestClient(create_app(boom)) as c:
        assert c.get("/docs").status_code == 200
        h = c.get("/health")
        assert h.status_code == 503 and "model download failed" in h.text
        r = c.post("/retrieve", json={"query": "x"})
        assert r.status_code == 503 and "model download failed" in r.json()["detail"]
        assert c.post("/evaluate", json={"dataset": [{"query": "q", "relevant_doc_ids": ["a"]}]}).status_code == 503


def test_components_are_built_once_not_per_request(tmp_path, monkeypatch):
    calls = []
    service = build_service(tmp_path, monkeypatch)
    def factory():
        calls.append(1)
        return service
    with TestClient(create_app(factory)) as c:
        for _ in range(3):
            assert c.post("/retrieve", json={"query": "heart"}).status_code == 200
    assert len(calls) == 1


# --------------------------------------------------------------- retrieve ----
def test_retrieve_returns_documents_scores_metadata_timings(client):
    r = client.post("/retrieve", json={"query": "heart blood", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success" and body["query"] == "heart blood"
    assert body["rewritten_query"] is None and body["decomposed_queries"] is None
    assert body["mode"] == "hybrid" and body["top_k_applied"] == 3
    assert body["total_results"] == len(body["results"]) == 3
    top = body["results"][0]
    assert top["rank"] == 1 and top["content"] and top["chunk_id"] and top["doc_id"].startswith("chunk:")
    assert top["source_info"]["source"].endswith(".pdf")
    assert top["metadata"]["source"] and "rerank_score" not in top["metadata"]
    assert top["scores"]["rerank_score"] is not None and top["scores"]["rrf_score"] is not None
    assert [d["rank"] for d in body["results"]] == [1, 2, 3]
    scores = [d["scores"]["rerank_score"] for d in body["results"]]
    assert scores == sorted(scores, reverse=True)
    t = body["timings"]
    for key in ("bm25_search_ms", "vector_search_ms", "splade_search_ms",
                "rrf_fusion_ms", "reranking_ms", "total_ms", "pipeline_total_ms"):
        assert t[key] is not None and t[key] >= 0, key
    assert t["query_rewriting_ms"] is None and t["query_decomposition_ms"] is None
    assert t["slowest_stage"] in {"bm25_search", "vector_search", "splade_search", "rrf_fusion",
                                  "deduplication", "reranking", "threshold",
                                  "semantic_deduplication", "query_normalization"}
    assert any("rewriting" in n for n in body["notes"])
    assert "rerank_score" in body["score_info"]


def test_top_k_is_capped_by_configured_limit_and_says_so(tmp_path, monkeypatch):
    service = build_service(tmp_path, monkeypatch, final_top_k=2, reranker_output_k=10)
    with TestClient(create_app(lambda: service)) as c:
        body = c.post("/retrieve", json={"query": "heart blood", "top_k": 50}).json()
    assert body["top_k_applied"] == 2 and len(body["results"]) <= 2
    assert any("final_top_k" in n for n in body["notes"])


def test_single_mode_nulls_stages_that_did_not_run(client):
    body = client.post("/retrieve", json={"query": "heart blood", "mode": "bm25"}).json()
    t = body["timings"]
    assert body["mode"] == "bm25"
    assert t["bm25_search_ms"] is not None
    assert t["vector_search_ms"] is None and t["splade_search_ms"] is None and t["rrf_fusion_ms"] is None
    assert all(d["scores"]["rrf_score"] is None for d in body["results"])


def test_empty_result_is_a_200_with_a_note(client):
    r = client.post("/retrieve", json={"query": "zzzz qqqq", "mode": "bm25"})
    body = r.json()
    assert r.status_code == 200 and body["results"] == [] and body["total_results"] == 0
    assert any("No documents" in n for n in body["notes"])


def test_missing_metadata_is_tolerated(service, client, monkeypatch):
    from langchain_core.documents import Document
    original = service.retriever.retrieval_pipeline_debug
    def stripped(*a, **k):
        lists, queries, traces = original(*a, **k)
        lists = [[Document(page_content=d.page_content, metadata={}) for d in l] for l in lists]
        return lists, queries, traces
    monkeypatch.setattr(service.retriever, "retrieval_pipeline_debug", stripped)
    r = client.post("/retrieve", json={"query": "heart blood"})
    assert r.status_code == 200
    d = r.json()["results"][0]
    assert d["chunk_id"] is None and d["source_info"]["source"] is None and d["content"]


@pytest.mark.parametrize("payload", [
    {"query": ""}, {"query": "   "}, {"query": "x", "top_k": 0},
    {"query": "x", "mode": "dense"}, {}, {"query": "x" * 2001}])
def test_invalid_requests_are_422(client, payload):
    assert client.post("/retrieve", json=payload).status_code == 422


def test_decomposition_is_timed_and_merged(service, client, monkeypatch):
    def fake_decompose(query):
        time.sleep(0.02)
        return [Query("heart blood", "heart blood"), Query("kidney dialysis", "kidney dialysis")]
    monkeypatch.setattr(service.retriever.query_processor, "decompose_query", fake_decompose)
    body = client.post("/retrieve", json={"query": "heart and kidney", "decomposition": True}).json()
    assert [q["original_query"] for q in body["decomposed_queries"]] == ["heart blood", "kidney dialysis"]
    assert len(body["query_results"]) == 2
    assert body["timings"]["query_decomposition_ms"] >= 20
    ids = [d["chunk_id"] for d in body["results"]]
    assert len(ids) == len(set(ids)) and body["total_results"] == len(ids)
    assert [d["rank"] for d in body["results"]] == list(range(1, len(ids) + 1))


def test_decomposition_llm_failure_is_502(service, client, monkeypatch):
    def fail(query):
        raise ConnectionError("groq unreachable")
    monkeypatch.setattr(service.retriever.query_processor, "decompose_query", fail)
    r = client.post("/retrieve", json={"query": "x", "decomposition": True})
    assert r.status_code == 502 and "groq unreachable" in r.json()["detail"]


def test_unexpected_pipeline_error_is_500(service, client, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(service.retriever, "retrieval_pipeline_debug", broken)
    r = client.post("/retrieve", json={"query": "x"})
    assert r.status_code == 500 and "kaboom" in r.json()["detail"]


def test_splade_mode_with_dead_splade_is_503(tmp_path, monkeypatch):
    class Dead(FakeSpladeEncoder):
        @property
        def signature(self):
            raise RuntimeError("no model")
    service = build_service(tmp_path, monkeypatch, encoder=Dead())
    with TestClient(create_app(lambda: service)) as c:
        assert c.get("/health").json()["components"]["splade"]["ok"] is False
        assert c.post("/retrieve", json={"query": "heart", "mode": "splade"}).status_code == 503
        body = c.post("/retrieve", json={"query": "heart blood"}).json()    # hybrid survives
        assert body["total_results"] > 0 and any("SPLADE" in n for n in body["notes"])


# ------------------------------------------------------------------ debug ----
STAGE_ORDER = ["vector", "bm25", "splade", "rrf", "after_dedup", "reranker_input",
               "after_rerank", "after_threshold", "after_semantic_dedup", "final"]


def test_debug_exposes_every_stage_with_content_ids_ranks_scores(client):
    body = client.post("/retrieve/debug", json={"query": "heart blood", "top_k": 3}).json()
    assert body["rewritten_query"] is None
    (run,) = body["runs"]
    assert [s["name"] for s in run["stages"]] == STAGE_ORDER
    assert run["active_methods"] == ["vector", "bm25", "splade"]
    stages = {s["name"]: s for s in run["stages"]}
    assert all(s["ran"] for s in stages.values())
    for name, field in [("bm25", "bm25_score"), ("vector", "similarity_score"),
                        ("splade", "splade_score"), ("rrf", "rrf_score"),
                        ("after_rerank", "rerank_score")]:
        docs = stages[name]["documents"]
        assert docs, name
        assert [d["rank"] for d in docs] == list(range(1, len(docs) + 1))
        for d in docs:
            assert d["content"] and d["content_available"] and d["chunk_id"] and d["doc_id"]
            assert d["metadata"]["source"] and d["scores"][field] is not None, (name, field)
    # scores are never invented: a stage only carries its own score
    assert all(d["scores"]["bm25_score"] is None for d in stages["vector"]["documents"])
    assert all(d["scores"]["rerank_score"] is None for d in stages["bm25"]["documents"])
    assert all(d["scores"]["rerank_score"] is None for d in stages["rrf"]["documents"])
    # final stage honours top_k and equals the /retrieve ranking
    assert len(stages["final"]["documents"]) == 3 == len(body["final_results"])
    plain = client.post("/retrieve", json={"query": "heart blood", "top_k": 3}).json()
    assert [d["chunk_id"] for d in plain["results"]] == [d["chunk_id"] for d in body["final_results"]]
    assert run["candidate_funnel"]["bm25"] == len(stages["bm25"]["documents"])


def test_debug_marks_stages_that_do_not_exist_in_the_mode(client):
    run = client.post("/retrieve/debug", json={"query": "heart blood", "mode": "vector"}).json()["runs"][0]
    stages = {s["name"]: s for s in run["stages"]}
    assert run["active_methods"] == ["vector"] and run["mode"] == "vector"
    assert stages["vector"]["ran"] and not stages["bm25"]["ran"] and not stages["rrf"]["ran"]
    assert stages["bm25"]["documents"] == [] and stages["rrf"]["documents"] == []
    assert stages["after_rerank"]["documents"]


def test_debug_reports_branch_errors_without_failing(tmp_path, monkeypatch):
    service = build_service(tmp_path, monkeypatch, encoder=BrokenEncoder())
    with TestClient(create_app(lambda: service)) as c:
        run = c.post("/retrieve/debug", json={"query": "heart blood"}).json()["runs"][0]
    assert "splade" in run["branch_errors"]
    assert run["active_methods"] == ["vector", "bm25", "splade"]
    assert next(s for s in run["stages"] if s["name"] == "splade")["documents"] == []


def test_debug_with_decomposition_gives_one_run_per_subquery(service, client, monkeypatch):
    monkeypatch.setattr(service.retriever.query_processor, "decompose_query",
                        lambda query: [Query("heart", "heart"), Query("kidney", "kidney")])
    body = client.post("/retrieve/debug", json={"query": "both", "decomposition": True}).json()
    assert [r["query"]["original_query"] for r in body["runs"]] == ["heart", "kidney"]
    assert body["timings"]["query_decomposition_ms"] is not None


def test_stage_timings_add_up_sensibly(client):
    t = client.post("/retrieve", json={"query": "heart blood"}).json()["timings"]
    parts = sum(t[k] for k in ("query_normalization_ms", "bm25_search_ms", "vector_search_ms",
                               "splade_search_ms", "rrf_fusion_ms", "deduplication_ms",
                               "reranking_ms", "threshold_ms", "semantic_deduplication_ms"))
    assert parts <= t["pipeline_total_ms"] + 1.0     # stages never exceed the measured total
    assert t["pipeline_total_ms"] <= t["total_ms"] + 1.0
