import pytest
from fastapi.testclient import TestClient

from fakes import BrokenEncoder
from helpers import CORPUS
from src.api.main import create_app
from src.api.services.metrics import compute_query_metrics
from test_api import FakeRerankerModel, build_service  # noqa: F401  (fixtures reused)
from test_api import client, service  # noqa: F401

KEYS = {"precision_at_k", "recall_at_k", "f1_at_k", "mrr", "average_precision",
        "ndcg_at_k", "hit_rate_at_k"}


def by_word(client):
    """Map a distinctive word -> the chunk whose text contains it."""
    chunks = client.get("/corpus/chunks").json()["chunks"]
    words = {"heart": "heart pumps", "cardiac": "Cardiac arrest", "renal": "Renal failure",
             "glucose": "Glucose levels", "quick": "quick brown fox"}
    found = {k: next(c for c in chunks if phrase in c["preview"]) for k, phrase in words.items()}
    assert len({c["chunk_id"] for c in found.values()}) == len(words)   # all distinct
    return found


def dataset(client):
    ids = by_word(client)
    return [
        {"query": "heart blood pumps", "relevant_doc_ids": [ids["heart"]["chunk_id"]]},
        {"query": "renal dialysis", "relevant_doc_ids": [ids["renal"]["chunk_id"]]},
        {"query": "glucose diabetes monitored", "relevant_doc_ids": [ids["glucose"]["chunk_id"]]},
    ]


# ---------------------------------------------------------------- corpus ----
def test_corpus_chunks_pagination_and_source_filter(client):
    body = client.get("/corpus/chunks", params={"limit": 2}).json()
    assert body["total_chunks"] == len(CORPUS) and body["returned"] == 2
    assert all(c["chunk_id"] and c["source"] and c["preview"] for c in body["chunks"])
    page2 = client.get("/corpus/chunks", params={"limit": 2, "offset": 2}).json()
    assert {c["chunk_id"] for c in body["chunks"]}.isdisjoint({c["chunk_id"] for c in page2["chunks"]})
    only = client.get("/corpus/chunks", params={"source": "cardio.pdf"}).json()
    assert only["total_chunks"] == 2 and {c["source"] for c in only["chunks"]} == {"cardio.pdf"}
    assert client.get("/corpus/chunks", params={"limit": 0}).status_code == 422


# ------------------------------------------------------- configurations ----
def test_configurations_listing(client):
    body = client.get("/evaluate/configurations").json()
    configs = {c["name"]: c for c in body["configurations"]}
    assert set(configs) == {"bm25", "vector", "splade", "hybrid", "hybrid_rerank",
                            "hybrid3", "hybrid3_rerank", "pipeline"}
    assert configs["hybrid_rerank"]["components"] == ["vector", "bm25", "reranker"]
    assert configs["bm25"]["reranked"] is False and configs["bm25"]["max_k"] == 5
    assert all(c["available"] for c in configs.values())


# -------------------------------------------------------------- evaluate ----
def test_evaluate_single_configuration_shape_and_values(client):
    ds = dataset(client)
    r = client.post("/evaluate", json={"dataset": ds, "configuration": "bm25", "k": 3})
    assert r.status_code == 200
    body = r.json()
    ev = body["evaluation"]
    assert ev["status"] == "success" and ev["num_queries"] == 3 and ev["k"] == 3
    assert ev["duration_seconds"] > 0 and ev["average_latency_ms"] > 0
    assert set(ev["average_metrics"]) == KEYS and len(ev["per_query"]) == 3
    assert set(body["metric_definitions"]) == KEYS and body["warnings"] == []
    # average == macro mean of the per-query numbers
    for key in KEYS:
        mean = sum(q["metrics"][key] for q in ev["per_query"]) / 3
        assert ev["average_metrics"][key] == pytest.approx(mean)
    # each query's metrics == independent recomputation from the ids it reports
    for q in ev["per_query"]:
        expected = compute_query_metrics(q["retrieved_ids"], q["relevant_doc_ids"], 3)
        assert q["metrics"] == pytest.approx(expected)
        assert len(q["retrieved_ids"]) <= 3 and q["latency_ms"] > 0
    # these lexical queries have an obvious right answer
    assert ev["average_metrics"]["hit_rate_at_k"] == 1.0
    assert ev["average_metrics"]["mrr"] == 1.0


def test_metrics_reflect_a_deliberately_wrong_dataset(client):
    ids = by_word(client)
    ds = [{"query": "renal dialysis", "relevant_doc_ids": [ids["quick"]["chunk_id"]]}]  # wrong chunk
    ev = client.post("/evaluate", json={"dataset": ds, "configuration": "bm25", "k": 3}).json()["evaluation"]
    assert all(v == 0.0 for v in ev["average_metrics"].values())
    assert ev["per_query"][0]["first_relevant_rank"] is None and ev["per_query"][0]["hits"] == []


def test_first_relevant_rank_and_partial_credit(client):
    ids = by_word(client)
    ds = [{"query": "heart blood pumps",
           "relevant_doc_ids": [ids["heart"]["chunk_id"], ids["cardiac"]["chunk_id"]]}]
    q = client.post("/evaluate", json={"dataset": ds, "configuration": "bm25", "k": 2}
                    ).json()["evaluation"]["per_query"][0]
    assert q["first_relevant_rank"] == 1 and len(q["hits"]) >= 1
    assert q["metrics"]["recall_at_k"] == pytest.approx(len(q["hits"]) / 2)


@pytest.mark.parametrize("cfg", ["bm25", "vector", "splade", "hybrid", "hybrid_rerank",
                                 "hybrid3", "hybrid3_rerank", "pipeline"])
def test_every_configuration_runs_on_real_components(client, cfg):
    ds = dataset(client)
    r = client.post("/evaluate", json={"dataset": ds, "configuration": cfg, "k": 2})
    assert r.status_code == 200, r.text
    ev = r.json()["evaluation"]
    assert ev["status"] == "success" and set(ev["average_metrics"]) == KEYS
    assert all(len(q["retrieved_ids"]) <= 2 for q in ev["per_query"])


def test_rerank_configuration_actually_uses_the_reranker(service, client, monkeypatch):
    calls = []
    original = FakeRerankerModel.predict
    monkeypatch.setattr(FakeRerankerModel, "predict",
                        lambda self, pairs, **kw: calls.append(len(pairs)) or original(self, pairs, **kw))
    ds = dataset(client)[:1]
    client.post("/evaluate", json={"dataset": ds, "configuration": "hybrid", "k": 2})
    assert calls == []                                     # no reranker without _rerank
    client.post("/evaluate", json={"dataset": ds, "configuration": "hybrid_rerank", "k": 2})
    assert len(calls) == 1


def test_bm25_configuration_does_not_touch_vector_or_splade(service, client, monkeypatch):
    def forbid(*a, **k):
        raise AssertionError("must not be called")
    monkeypatch.setattr(service.retriever.vector_retriever, "retrieve", forbid)
    monkeypatch.setattr(service.retriever.splade_retriever, "retrieve", forbid)
    r = client.post("/evaluate", json={"dataset": dataset(client), "configuration": "bm25", "k": 2})
    assert r.status_code == 200


def test_id_field_file_level_evaluation(client):
    ds = [{"query": "heart blood pumps", "relevant_doc_ids": ["cardio.pdf"]},
          {"query": "renal dialysis", "relevant_doc_ids": ["renal.pdf"]}]
    ev = client.post("/evaluate", json={"dataset": ds, "configuration": "bm25", "k": 3,
                                        "id_field": "file_id"}).json()["evaluation"]
    assert ev["id_field"] == "file_id" and ev["average_metrics"]["hit_rate_at_k"] == 1.0
    for q in ev["per_query"]:                       # chunks of one file collapse to one id
        ids = [i for i in q["retrieved_ids"] if i]
        assert len(ids) == len(set(ids))


def test_unknown_relevant_ids_produce_warnings(client):
    ds = [{"query": "heart", "relevant_doc_ids": ["doc_1", "doc_2"]}]
    body = client.post("/evaluate", json={"dataset": ds, "configuration": "bm25", "k": 2}).json()
    assert any("do not exist" in w for w in body["warnings"])
    assert body["evaluation"]["per_query"][0]["unknown_relevant_ids"] == ["doc_1", "doc_2"]


def test_k_larger_than_pool_is_rejected_not_silently_capped(client):
    ds = dataset(client)
    r = client.post("/evaluate", json={"dataset": ds, "configuration": "bm25", "k": 6})
    assert r.status_code == 422 and "max_k" in r.json()["detail"] and "bm25" in r.json()["detail"]


@pytest.mark.parametrize("payload", [
    {"dataset": []},
    {"dataset": [{"query": "", "relevant_doc_ids": ["a"]}]},
    {"dataset": [{"query": "q", "relevant_doc_ids": []}]},
    {"dataset": [{"query": "q", "relevant_doc_ids": ["a"]}], "configuration": "magic"},
    {"dataset": [{"query": "q", "relevant_doc_ids": ["a"]}], "k": 0},
    {"dataset": [{"query": "q", "relevant_doc_ids": ["a"]}], "id_field": "title"},
    {"dataset": [{"query": "q"}]}])
def test_invalid_evaluation_requests_are_422(client, payload):
    assert client.post("/evaluate", json=payload).status_code == 422


def test_unavailable_configuration_single_is_503(tmp_path, monkeypatch):
    class Dead(BrokenEncoder):
        @property
        def signature(self):
            raise RuntimeError("no splade model")
    service = build_service(tmp_path, monkeypatch, encoder=Dead())
    with TestClient(create_app(lambda: service)) as c:
        ds = dataset(c)
        r = c.post("/evaluate", json={"dataset": ds, "configuration": "splade", "k": 2})
        assert r.status_code == 503 and "splade" in r.json()["detail"]


# --------------------------------------------------------------- compare ----
def test_compare_default_four_configurations(client):
    ds = dataset(client)
    r = client.post("/evaluate/compare", json={"dataset": ds, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success" and body["num_queries"] == 3 and body["k"] == 3
    assert [e["configuration"] for e in body["evaluations"]] == ["bm25", "vector", "hybrid", "hybrid_rerank"]
    assert set(body["summary"]) == {"bm25", "vector", "hybrid", "hybrid_rerank"}
    assert set(body["best_by_metric"]) == KEYS and body["duration_seconds"] > 0
    for metric, winner in body["best_by_metric"].items():
        assert body["summary"][winner][metric] == max(s[metric] for s in body["summary"].values())
    # all configurations were scored on the identical dataset and K
    assert {len(e["per_query"]) for e in body["evaluations"]} == {3}


def test_compare_is_consistent_with_single_evaluate(client):
    ds = dataset(client)
    cmp_ = client.post("/evaluate/compare", json={"dataset": ds, "k": 3,
                                                  "configurations": ["bm25", "hybrid"]}).json()
    for name in ("bm25", "hybrid"):
        single = client.post("/evaluate", json={"dataset": ds, "configuration": name, "k": 3}
                             ).json()["evaluation"]["average_metrics"]
        assert cmp_["summary"][name] == pytest.approx(single)


def test_compare_reports_partial_when_a_configuration_is_unavailable(tmp_path, monkeypatch):
    class Dead(BrokenEncoder):
        @property
        def signature(self):
            raise RuntimeError("no splade model")
    service = build_service(tmp_path, monkeypatch, encoder=Dead())
    with TestClient(create_app(lambda: service)) as c:
        body = c.post("/evaluate/compare", json={"dataset": dataset(c), "k": 2,
                      "configurations": ["bm25", "splade", "hybrid3"]}).json()
    status = {e["configuration"]: e["status"] for e in body["evaluations"]}
    assert status == {"bm25": "success", "splade": "unavailable", "hybrid3": "unavailable"}
    assert body["status"] == "partial" and list(body["summary"]) == ["bm25"]
    assert any("splade" in w for w in body["warnings"])


def test_failure_mid_evaluation_reports_failed_without_partial_metrics(tmp_path, monkeypatch):
    service = build_service(tmp_path, monkeypatch, encoder=BrokenEncoder())  # fails per query
    with TestClient(create_app(lambda: service)) as c:
        body = c.post("/evaluate/compare", json={"dataset": dataset(c), "k": 2,
                      "configurations": ["bm25", "splade", "hybrid3"]}).json()
    by = {e["configuration"]: e for e in body["evaluations"]}
    assert by["bm25"]["status"] == "success"
    # strict evaluation: a SPLADE branch error must NOT be hidden by fusing the survivors
    assert by["splade"]["status"] == "failed" and by["splade"]["average_metrics"] is None
    assert by["hybrid3"]["status"] == "failed" and "model exploded" in by["hybrid3"]["error"]
    assert by["splade"]["per_query"] == []


def test_zero_rrf_weight_cannot_masquerade_as_a_named_hybrid(tmp_path, monkeypatch):
    service = build_service(tmp_path, monkeypatch, rrf_weights={"bm25": 0})
    with TestClient(create_app(lambda: service)) as c:
        body = c.post("/evaluate/compare", json={"dataset": dataset(c), "k": 2,
                      "configurations": ["hybrid"]}).json()
    ev = body["evaluations"][0]
    assert ev["status"] == "failed" and "RRF_WEIGHT" in ev["error"]
