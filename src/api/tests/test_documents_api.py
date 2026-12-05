"""Upload / list / get / delete, end to end.

Runs the project's REAL indexing pipeline (PDFLoader -> cleaner -> heading
splitter -> chunker -> dedup -> ids -> ChromaDB) on real PDFs, starting from an
EMPTY database. Stand-ins: fake embedding vectors, a local tokenizer (no
HuggingFace download), fake cross-encoder and SPLADE encoder.
"""
import asyncio
import hashlib
import sys
import time

import httpx
import pymupdf
import pytest
import transformers
from fastapi.testclient import TestClient

from fakes import FakeSpladeEncoder
from helpers import make_config, make_store
from src.api.config import ApiSettings
from src.api.main import create_app
from src.api.services.retrieval_service import RetrievalService
from src.indexing.loaders.settings import settings as indexing_settings
from src.retrieval.retriever import Retriever
from test_api import FakeRerankerModel

# 3 sections each: with only 2 chunks BM25's idf for a term in 1 chunk is exactly 0
# (log((2-1+.5)/(1+.5))), and the existing retriever drops zero scores. Real books are larger.
CARDIO = [("Cardiac Arrest", "Immediate defibrillation and CPR restore the heartbeat."),
          ("Hypertension", "Elevated blood pressure is treated with diuretics."),
          ("Angina", "Chest pain on exertion is relieved by nitroglycerin.")]
RENAL = [("Renal Failure", "Haemodialysis removes waste when kidneys fail."),
         ("Anemia", "Erythropoietin corrects anemia in chronic kidney disease."),
         ("Stones", "Lithotripsy fragments calculi in the urinary tract.")]
N = 3   # chunks per test PDF (one per heading)
WORDS = "the of and a to in is for with when immediate cardiac arrest heart blood pressure".split()


def make_pdf(path, sections, encrypt=False):
    pdf = pymupdf.open()
    page = pdf.new_page()
    y = 72
    for head, body in sections:
        page.insert_text((72, y), head, fontsize=22); y += 34
        page.insert_text((72, y), body, fontsize=11); y += 44
    if encrypt:
        pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    else:
        pdf.save(path)
    return path.read_bytes()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """(client, store, documents_dir, tmp_path) on an EMPTY database."""
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))))
    transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / "tok")
    monkeypatch.setattr(indexing_settings, "EMBEDDING_MODEL_NAME", str(tmp_path / "tok"))

    store = make_store(tmp_path, monkeypatch, rows=[])
    retriever = Retriever(store, make_config(tmp_path, retrieval_mode="hybrid"),
                          splade_encoder=FakeSpladeEncoder())
    service = RetrievalService(retriever, FakeRerankerModel(), store)
    service.warmup()
    docs_dir = tmp_path / "documents"
    app = create_app(lambda: service, api_settings=ApiSettings(documents_dir=docs_dir, max_upload_mb=1))
    with TestClient(app) as client:
        yield client, store, docs_dir, tmp_path


def pdf_bytes(tmp_path, name, sections, **kw):
    return make_pdf(tmp_path / name, sections, **kw)


def upload(client, data, name="Book.pdf", ctype="application/pdf"):
    return client.post("/documents/upload", files={"file": (name, data, ctype)})


def chunks_of(store, document_id):
    return store.get_vector_store().get(where={"file_id": document_id}, include=["documents", "metadatas"])


def retrieve(client, query, mode=None):
    body = {"query": query}
    if mode:
        body["mode"] = mode
    r = client.post("/retrieve", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def file_ids(result):
    return {d["file_id"] for d in result["results"]}


# ------------------------------------------------------------- empty db ----
def test_api_starts_on_an_empty_database_and_retrieval_returns_nothing(env):
    client, store, *_ = env
    health = client.get("/health").json()
    assert health["status"] == "healthy" and health["components"]["vector_store"]["detail"]["chunks"] == 0
    assert health["components"]["documents"]["ok"] is True
    assert any("empty" in w for w in health["warnings"])
    for mode in (None, "bm25", "vector", "splade"):
        assert retrieve(client, "anything", mode)["total_results"] == 0
    assert client.get("/documents").json() == {
        "status": "success", "total_documents": 0, "total_chunks": 0,
        "returned": 0, "offset": 0, "limit": 50, "documents": []}


# --------------------------------------------------------------- upload ----
def test_upload_indexes_with_the_real_pipeline(env):
    client, store, docs_dir, tmp = env
    data = pdf_bytes(tmp, "src.pdf", CARDIO)
    r = upload(client, data, "Cardiology Handbook.pdf")
    assert r.status_code == 201, r.text
    body = r.json()

    stored_name = f"{hashlib.sha256(data).hexdigest()[:16]}_Cardiology_Handbook.pdf"
    document_id = hashlib.sha256(stored_name.encode()).hexdigest()
    assert body["status"] == "indexed" and body["document_id"] == document_id
    assert body["filename"] == "Cardiology_Handbook.pdf"
    assert body["content_hash"] == hashlib.sha256(data).hexdigest()
    assert body["indexing_duration"] > 0 and body["warnings"] == []

    stored = chunks_of(store, document_id)
    assert body["number_of_chunks"] == len(stored["ids"]) == N        # one per heading
    for md in stored["metadatas"]:                                     # pipeline's own metadata
        assert md["file_id"] == document_id and md["version_id"] == body["content_hash"]
        assert md["file_name"] == stored_name and md["total_chunks"] == N and md["chunk_id"]
    assert (docs_dir / stored_name).is_file()
    assert not list((docs_dir / ".incoming").iterdir())                # temp file cleaned
    # internal paths never leak
    assert str(tmp) not in r.text and str(docs_dir) not in r.text


def test_new_document_is_searchable_immediately_without_restart(env):
    client, store, docs_dir, tmp = env
    assert retrieve(client, "defibrillation", "bm25")["total_results"] == 0
    document_id = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO), "Cardio.pdf").json()["document_id"]

    for mode in ("bm25", "vector", "splade", "hybrid"):
        result = retrieve(client, "defibrillation", mode)
        assert result["total_results"] > 0, mode
        assert document_id in file_ids(result), mode
    top = retrieve(client, "defibrillation")["results"][0]                   # full pipeline incl. reranker
    assert "defibrillation" in top["content"] and top["scores"]["rerank_score"] is not None
    assert top["source_info"]["source"].endswith("Cardio.pdf")              # file_name fallback

    debug = client.post("/retrieve/debug", json={"query": "defibrillation"}).json()["runs"][0]
    stages = {s["name"]: s for s in debug["stages"]}
    assert stages["bm25"]["documents"] and stages["splade"]["documents"] and stages["after_rerank"]["documents"]


def test_upload_response_matches_reported_health_of_indexes(env):
    client, *_ , tmp = env
    body = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO)).json()
    assert body["retrieval_indexes"]["bm25"] == {"ok": True, "chunks": N, "detail": {}, "error": None}
    assert body["retrieval_indexes"]["splade"]["ok"] and body["retrieval_indexes"]["splade"]["chunks"] == N
    health = client.get("/health").json()
    assert health["status"] == "healthy" and health["components"]["bm25"]["detail"]["indexed_chunks"] == N


def test_arabic_and_unsafe_filenames(env):
    client, store, docs_dir, tmp = env
    data = pdf_bytes(tmp, "a.pdf", CARDIO)
    r = upload(client, data, "../../evil name.PDF")
    assert r.status_code == 201 and r.json()["filename"] == "evil_name.pdf"
    assert not (tmp / "evil_name.pdf").exists() and not (tmp.parent / "evil_name.pdf").exists()
    assert all(p.parent == docs_dir or p.name == ".incoming" for p in docs_dir.iterdir())
    r2 = upload(client, pdf_bytes(tmp, "b.pdf", RENAL), "كتاب الطب.pdf")
    assert r2.status_code == 201, r2.text
    assert r2.json()["filename"] == "كتاب_الطب.pdf"


# ------------------------------------------------------------ duplicates ----
def test_same_pdf_twice_is_a_safe_noop(env):
    client, store, docs_dir, tmp = env
    data = pdf_bytes(tmp, "a.pdf", CARDIO)
    first = upload(client, data, "Book.pdf")
    count = len(store.get_vector_store().get()["ids"])
    second = upload(client, data, "Book.pdf")
    assert first.status_code == 201 and second.status_code == 200
    b = second.json()
    assert b["status"] == "duplicate" and b["document_id"] == first.json()["document_id"]
    assert b["number_of_chunks"] == N and b["duplicate_of"] == "Book.pdf"
    assert len(store.get_vector_store().get()["ids"]) == count
    assert len([p for p in docs_dir.iterdir() if p.is_file()]) == 1
    assert client.get("/documents").json()["total_documents"] == 1


def test_same_content_under_another_name_is_also_a_duplicate(env):
    client, store, docs_dir, tmp = env
    data = pdf_bytes(tmp, "a.pdf", CARDIO)
    first = upload(client, data, "Original.pdf").json()
    again = upload(client, data, "Renamed copy.pdf")
    assert again.status_code == 200 and again.json()["document_id"] == first["document_id"]
    assert again.json()["filename"] == "Original.pdf"
    assert client.get("/documents").json()["total_documents"] == 1


def test_overlapping_chunks_from_another_document_are_reported_not_hidden(env):
    client, store, docs_dir, tmp = env
    upload(client, pdf_bytes(tmp, "a.pdf", CARDIO), "A.pdf")
    overlap = [CARDIO[0], ("Other", "Unrelated paragraph text here."),
               ("Misc", "Further distinct material appears in this section.")]   # chunk 1 identical to A's
    body = upload(client, pdf_bytes(tmp, "c.pdf", overlap), "C.pdf").json()
    assert body["status"] == "indexed" and body["number_of_chunks"] == 2
    assert any("1 of 3 chunks were not stored" in w for w in body["warnings"])
    detail = client.get(f"/documents/{body['document_id']}").json()["document"]
    assert detail["number_of_chunks"] == 2 and detail["expected_chunks"] == 3


# ------------------------------------------------------------ list / get ----
def test_list_and_get_documents(env):
    client, store, docs_dir, tmp = env
    a = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO), "Cardio.pdf").json()
    b = upload(client, pdf_bytes(tmp, "b.pdf", RENAL), "Renal.pdf").json()
    listing = client.get("/documents").json()
    assert listing["total_documents"] == 2 and listing["total_chunks"] == 2 * N
    assert {d["document_id"]: d["number_of_chunks"] for d in listing["documents"]} == {
        a["document_id"]: N, b["document_id"]: N}
    d = listing["documents"][0]
    assert d["filename"] in ("Cardio.pdf", "Renal.pdf") and d["total_pages"] == 1
    assert d["file_size_bytes"] > 0 and d["content_hash"] and d["format"] == "pdf" and d["uploaded_at"]
    page = client.get("/documents", params={"limit": 1, "offset": 1}).json()
    assert page["returned"] == 1 and page["total_documents"] == 2

    detail = client.get(f"/documents/{a['document_id']}").json()["document"]
    assert detail["filename"] == "Cardio.pdf" and detail["number_of_chunks"] == detail["expected_chunks"] == N
    assert detail["chunks_by_type"] == {"text": N} and len(detail["sample_chunks"]) == N
    assert all(c["file_id"] == a["document_id"] and c["preview"] for c in detail["sample_chunks"])
    assert client.get("/documents/unknown-id").status_code == 404
    assert client.get("/documents", params={"limit": 0}).status_code == 422


def test_new_documents_work_with_corpus_and_evaluation_endpoints(env):
    client, store, docs_dir, tmp = env
    doc = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO), "Cardio.pdf").json()
    by_doc = client.get("/corpus/chunks", params={"document_id": doc["document_id"]}).json()
    assert by_doc["total_chunks"] == N and {c["file_id"] for c in by_doc["chunks"]} == {doc["document_id"]}
    assert client.get("/corpus/chunks", params={"document_id": "nope"}).json()["total_chunks"] == 0
    chunks = client.get("/corpus/chunks", params={"source": "Cardio.pdf"}).json()
    assert chunks["total_chunks"] == 0                    # stored name carries the hash prefix
    stored = chunks_of(store, doc["document_id"])["metadatas"][0]["file_name"]
    by_stored = client.get("/corpus/chunks", params={"source": stored}).json()
    assert by_stored["total_chunks"] == N and by_stored["chunks"][0]["source"] == stored
    ev = client.post("/evaluate", json={
        "dataset": [{"query": "defibrillation", "relevant_doc_ids": [doc["document_id"]]}],
        "configuration": "bm25", "k": 1, "id_field": "file_id"}).json()["evaluation"]
    assert ev["average_metrics"]["hit_rate_at_k"] == 1.0 and ev["per_query"][0]["unknown_relevant_ids"] == []


# ---------------------------------------------------------------- delete ----
def test_delete_removes_only_that_documents_chunks_and_files(env):
    client, store, docs_dir, tmp = env
    a = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO), "Cardio.pdf").json()
    b = upload(client, pdf_bytes(tmp, "b.pdf", RENAL), "Renal.pdf").json()
    before_b = chunks_of(store, b["document_id"])

    r = client.delete(f"/documents/{a['document_id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "deleted" and body["chunks_deleted"] == N and body["stored_file_removed"] is True
    assert body["retrieval_indexes"]["bm25"]["chunks"] == N and body["warnings"] == []

    assert chunks_of(store, a["document_id"])["ids"] == []                    # gone from Chroma
    after_b = chunks_of(store, b["document_id"])
    assert after_b["ids"] == before_b["ids"] and after_b["documents"] == before_b["documents"]
    assert len(store.get_vector_store().get()["ids"]) == N                    # nothing else removed
    assert [p.name for p in docs_dir.iterdir() if p.is_file()] == [
        chunks_of(store, b["document_id"])["metadatas"][0]["file_name"]]      # only B's PDF remains

    for mode in ("bm25", "splade", "hybrid", "vector"):                        # A no longer retrievable
        assert a["document_id"] not in file_ids(retrieve(client, "defibrillation", mode)), mode
        assert b["document_id"] in file_ids(retrieve(client, "Haemodialysis", mode)), mode
    assert client.get(f"/documents/{a['document_id']}").status_code == 404
    assert client.delete(f"/documents/{a['document_id']}").status_code == 404
    assert client.get("/documents").json()["total_documents"] == 1


def test_deleting_the_last_document_leaves_a_working_empty_system(env):
    client, store, docs_dir, tmp = env
    doc = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO)).json()
    assert client.delete(f"/documents/{doc['document_id']}").status_code == 200
    assert retrieve(client, "defibrillation", "bm25")["total_results"] == 0
    assert retrieve(client, "defibrillation")["total_results"] == 0
    assert client.get("/health").json()["status"] == "healthy"
    # and it can be re-uploaded afterwards
    again = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO))
    assert again.status_code == 201 and retrieve(client, "defibrillation", "bm25")["total_results"] > 0


def test_reupload_after_delete_is_indexed_again_not_a_duplicate(env):
    client, store, docs_dir, tmp = env
    data = pdf_bytes(tmp, "a.pdf", CARDIO)
    first = upload(client, data).json()
    client.delete(f"/documents/{first['document_id']}")
    second = upload(client, data)
    assert second.status_code == 201 and second.json()["document_id"] == first["document_id"]
    assert second.json()["number_of_chunks"] == N


def test_delete_cannot_escape_the_documents_directory(env):
    client, store, docs_dir, tmp = env
    victim = tmp / "precious.txt"; victim.write_text("keep me")
    doc = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO)).json()
    coll = store.get_vector_store()._collection
    ids = coll.get(where={"file_id": doc["document_id"]})["ids"]
    coll.update(ids=ids, metadatas=[{"file_name": "../precious.txt"}] * len(ids))   # hostile metadata
    # file_id still matches via the where clause? update replaced metadata -> restore file_id
    coll.update(ids=ids, metadatas=[{"file_id": doc["document_id"], "file_name": "../precious.txt"}] * len(ids))
    assert client.delete(f"/documents/{doc['document_id']}").status_code == 200
    assert victim.read_text() == "keep me"


# ------------------------------------------------------------ validation ----
@pytest.mark.parametrize("name,ctype,data,code", [
    ("notes.txt", "text/plain", b"hello", 415),
    ("book.pdf", "text/plain", b"%PDF-1.4 x", 415),
    ("book.pdf", "application/octet-stream", b"%PDF-1.4 x", 415),
    ("book.docx", "application/pdf", b"%PDF-1.4 x", 415),
    ("fake.pdf", "application/pdf", b"<html>not a pdf</html>", 415),
    ("empty.pdf", "application/pdf", b"", 422),
    ("broken.pdf", "application/pdf", b"%PDF-1.4\n" + b"garbage" * 50, 422),
    ("big.pdf", "application/pdf", b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 10), 413),
    (".pdf", "application/pdf", b"%PDF-1.4 x", 422)])
def test_invalid_uploads_are_rejected_cleanly(env, name, ctype, data, code):
    client, store, docs_dir, tmp = env
    r = client.post("/documents/upload", files={"file": (name, data, ctype)})
    assert r.status_code == code, r.text
    assert str(tmp) not in r.text
    assert store.get_vector_store().get()["ids"] == []
    assert [p for p in docs_dir.iterdir() if p.is_file()] == []
    assert not list((docs_dir / ".incoming").iterdir())


def test_encrypted_and_blank_pdfs_are_422(env):
    client, store, docs_dir, tmp = env
    assert upload(client, pdf_bytes(tmp, "e.pdf", CARDIO, encrypt=True)).status_code == 422
    blank = pymupdf.open(); blank.new_page(); blank.save(tmp / "blank.pdf")
    r = upload(client, (tmp / "blank.pdf").read_bytes())
    assert r.status_code == 422 and "No text could be extracted" in r.json()["detail"]
    assert [p for p in docs_dir.iterdir() if p.is_file()] == [] and store.get_vector_store().get()["ids"] == []


def test_missing_file_field_is_422(env):
    client, *_ = env
    assert client.post("/documents/upload").status_code == 422
    assert client.post("/documents/upload", data={"file": "not-a-file"}).status_code == 422


# ----------------------------------------------------------- failure paths ----
class RaisingProcessor:
    def document_processing_pipeline(self, path, vector_store):
        raise RuntimeError(f"boom while reading {path}")


class PartialThenRaise:
    """Real indexing succeeds, then something fails: chunks must be rolled back."""
    def __init__(self, real):
        self.real = real
    def document_processing_pipeline(self, path, vector_store):
        self.real.document_processing_pipeline(path=path, vector_store=vector_store)
        raise RuntimeError("late failure")


@pytest.mark.parametrize("make", [lambda real: RaisingProcessor(), PartialThenRaise])
def test_indexing_failure_is_500_without_leaks_and_leaves_nothing_behind(env, make):
    client, store, docs_dir, tmp = env
    svc = client.app.state.document_service
    svc._processor = make(svc._processor)
    r = upload(client, pdf_bytes(tmp, "a.pdf", CARDIO))
    assert r.status_code == 500
    assert "boom" not in r.text and str(tmp) not in r.text and "RuntimeError" in r.json()["detail"]
    assert store.get_vector_store().get()["ids"] == []                        # rolled back
    assert [p for p in docs_dir.iterdir() if p.is_file()] == []
    # the system still works afterwards
    svc._processor = svc._load_processor()[0]
    assert upload(client, pdf_bytes(tmp, "a.pdf", CARDIO)).status_code == 201


def test_rollback_does_not_touch_other_documents(env):
    client, store, docs_dir, tmp = env
    good = upload(client, pdf_bytes(tmp, "b.pdf", RENAL), "Renal.pdf").json()
    svc = client.app.state.document_service
    svc._processor = PartialThenRaise(svc._load_processor()[0])
    assert upload(client, pdf_bytes(tmp, "a.pdf", CARDIO)).status_code == 500
    assert len(chunks_of(store, good["document_id"])["ids"]) == N
    assert len(store.get_vector_store().get()["ids"]) == N


def test_upload_reports_unavailable_pipeline(tmp_path, monkeypatch):
    """The uploaded snapshot's processor.py cannot import LoaderFactory (see conftest)."""
    import src.indexing.loader as loader_module
    monkeypatch.delattr(loader_module, "LoaderFactory")
    monkeypatch.delitem(sys.modules, "src.indexing.processor", raising=False)

    store = make_store(tmp_path, monkeypatch, rows=[])
    retriever = Retriever(store, make_config(tmp_path, retrieval_mode="hybrid"), splade_encoder=FakeSpladeEncoder())
    service = RetrievalService(retriever, FakeRerankerModel(), store)
    app = create_app(lambda: service, api_settings=ApiSettings(documents_dir=tmp_path / "docs"))
    with TestClient(app) as client:
        r = client.post("/documents/upload", files={"file": ("a.pdf", b"%PDF-1.4 x", "application/pdf")})
        assert r.status_code == 503 and "LoaderFactory" in r.json()["detail"]
        health = client.get("/health").json()
        assert health["status"] == "degraded" and health["components"]["documents"]["ok"] is False
        assert "LoaderFactory" in health["components"]["documents"]["error"]
        assert client.post("/retrieve", json={"query": "x"}).status_code == 200      # retrieval unaffected
        assert client.get("/documents").status_code == 200                           # listing still works


def test_documents_dir_failure_disables_only_documents(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"; blocker.write_text("a file, not a directory")
    store = make_store(tmp_path, monkeypatch)
    retriever = Retriever(store, make_config(tmp_path, retrieval_mode="hybrid"), splade_encoder=FakeSpladeEncoder())
    service = RetrievalService(retriever, FakeRerankerModel(), store)
    app = create_app(lambda: service, api_settings=ApiSettings(documents_dir=blocker / "docs"))
    with TestClient(app) as client:
        assert client.post("/retrieve", json={"query": "heart"}).status_code == 200
        r = client.get("/documents")
        assert r.status_code == 503 and "Document service is not available" in r.json()["detail"]


# ------------------------------------------------------------ concurrency ----
class SlowProcessor:
    def __init__(self, real, log, delay=0.5):
        self.real, self.log, self.delay = real, log, delay
    def document_processing_pipeline(self, path, vector_store):
        self.log.append(("start", time.perf_counter()))
        time.sleep(self.delay)
        out = self.real.document_processing_pipeline(path=path, vector_store=vector_store)
        self.log.append(("end", time.perf_counter()))
        return out


def test_indexing_does_not_block_the_event_loop_and_uploads_are_serialised(env):
    client, store, docs_dir, tmp = env
    app = client.app
    data_a, data_b = pdf_bytes(tmp, "a.pdf", CARDIO), pdf_bytes(tmp, "b.pdf", RENAL)
    log: list = []
    svc = app.state.document_service
    svc._processor = SlowProcessor(svc._processor, log)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as c:
            t0 = time.perf_counter()
            up_a = asyncio.create_task(c.post("/documents/upload", files={"file": ("A.pdf", data_a, "application/pdf")}))
            up_b = asyncio.create_task(c.post("/documents/upload", files={"file": ("B.pdf", data_b, "application/pdf")}))
            await asyncio.sleep(0.15)
            probe_start = time.perf_counter()
            probe = await c.get("/")                       # served while indexing runs
            probe_ms = (time.perf_counter() - probe_start) * 1000
            ra, rb = await asyncio.gather(up_a, up_b)
            return probe, probe_ms, ra, rb, time.perf_counter() - t0

    probe, probe_ms, ra, rb, total = asyncio.run(scenario())
    assert probe.status_code == 200 and probe_ms < 250        # not stuck behind 0.5 s indexing jobs
    assert ra.status_code == rb.status_code == 201 and total >= 1.0
    (s1, e1, s2, e2) = [t for _, t in sorted(log, key=lambda x: x[1])]
    assert e1 <= s2                                           # one writer at a time
    assert len(store.get_vector_store().get()["ids"]) == 2 * N


def test_route_functions_are_sync_so_fastapi_runs_them_in_a_thread():
    import inspect
    from src.api.routes import documents
    for fn in (documents.upload_document, documents.delete_document, documents.list_documents):
        assert not inspect.iscoroutinefunction(fn)


# ----------------------------------------------------------------- docs ----
def test_swagger_exposes_a_file_picker_for_upload(env):
    client, *_ = env
    schema = client.get("/openapi.json").json()
    op = schema["paths"]["/documents/upload"]["post"]
    content = op["requestBody"]["content"]
    assert list(content) == ["multipart/form-data"]
    body_schema = schema["components"]["schemas"][content["multipart/form-data"]["schema"]["$ref"].split("/")[-1]]
    assert body_schema["properties"]["file"]["format"] == "binary"
    assert {"201", "200", "413", "415", "422"} <= set(op["responses"])
    assert {"/documents", "/documents/{document_id}"} <= set(schema["paths"])
    assert {"delete", "get"} <= set(schema["paths"]["/documents/{document_id}"])


def test_api_settings_from_env(monkeypatch):
    monkeypatch.setenv("API_DOCUMENTS_DIR", "/tmp/x"); monkeypatch.setenv("API_MAX_UPLOAD_MB", "7")
    s = ApiSettings.from_env()
    assert str(s.documents_dir) == "/tmp/x" and s.max_upload_bytes == 7 * 1024 * 1024
    monkeypatch.setenv("API_MAX_UPLOAD_MB", "abc")
    with pytest.raises(ValueError):
        ApiSettings.from_env()
    monkeypatch.setenv("API_MAX_UPLOAD_MB", "0")
    with pytest.raises(ValueError):
        ApiSettings.from_env()
