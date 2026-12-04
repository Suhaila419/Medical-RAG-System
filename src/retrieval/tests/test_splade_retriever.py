import pytest

from fakes import BrokenEncoder, FakeSpladeEncoder
from helpers import CORPUS, add_rows, make_store
from src.retrieval.retrievers.splade_encoder import SpladeError
from src.retrieval.retrievers.splade_retriever import SpladeRetriever


def build(store, tmp_path, encoder=None, **kw):
    return SpladeRetriever(store, encoder or FakeSpladeEncoder(),
                           k=3, index_dir=str(tmp_path / "idx"), **kw)


def test_expansion_finds_document_with_no_literal_overlap(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    docs = build(store, tmp_path).retrieve("kidney problems")
    # "kidney" expands to "renal": the renal chunk never contains "kidney".
    assert "Renal failure" in docs[0].page_content
    assert "kidney" not in docs[0].page_content.lower()


def test_metadata_is_preserved_and_provenance_added(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    doc = build(store, tmp_path).retrieve("heart blood")[0]
    m = doc.metadata
    assert m["source"] == "cardio.pdf" and m["file_id"] == "cardio.pdf"
    assert m["chunk_id"] and m["chunk_index"] in (0, 1) and m["section"] == "S"
    assert m["from_splade"] is True and m["splade_rank"] == 1 and m["splade_score"] > 0


def test_results_ranked_and_zero_overlap_excluded(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    docs = build(store, tmp_path).retrieve("glucose diabetes", k=10)
    assert "Glucose levels" in docs[0].page_content
    assert all(d.metadata["splade_score"] > 0 for d in docs)
    assert [d.metadata["splade_rank"] for d in docs] == list(range(1, len(docs) + 1))
    assert len(docs) < len(CORPUS)  # unrelated chunks are not padded in


def test_empty_query_and_bad_k(tmp_path, monkeypatch):
    r = build(make_store(tmp_path, monkeypatch), tmp_path)
    assert r.retrieve("") == [] and r.retrieve("   ") == [] and r.retrieve("x", k=0) == []


def test_index_is_persisted_and_reused(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    first = FakeSpladeEncoder()
    build(store, tmp_path, first)
    assert first.encoded_texts == len(CORPUS)
    second = FakeSpladeEncoder()
    r2 = build(store, tmp_path, second)
    assert second.encoded_texts == 0           # loaded from disk, nothing re-encoded
    assert r2.retrieve("heart")


def test_incompatible_cached_index_is_rebuilt(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    build(store, tmp_path, FakeSpladeEncoder(tag="vocab-A"))
    other = FakeSpladeEncoder(tag="vocab-B")   # different vocabulary hash
    build(store, tmp_path, other)
    assert other.encoded_texts == len(CORPUS)


def test_refresh_encodes_only_new_chunks(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    enc = FakeSpladeEncoder()
    r = build(store, tmp_path, enc)
    assert not r.retrieve("tuberculosis antibiotics")
    add_rows(store, [("tb.pdf", "Tuberculosis is treated with antibiotics for months.")])
    before = enc.encoded_texts
    stats = r.refresh()
    assert stats["added"] == 1 and stats["removed"] == 0 and stats["total"] == len(CORPUS) + 1
    assert enc.encoded_texts == before + 1
    assert "Tuberculosis" in r.retrieve("tuberculosis antibiotics")[0].page_content


def test_deleted_chunks_disappear_after_refresh_and_are_survivable_before(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    r = build(store, tmp_path)
    chroma = store.get_vector_store()
    renal_id = [i for i, d in zip(*[chroma.get()["ids"], chroma.get()["documents"]]) if "Renal" in d][0]
    chroma.delete(ids=[renal_id])
    # stale index: the missing chunk is skipped instead of crashing
    assert all("Renal" not in d.page_content for d in r.retrieve("kidney renal dialysis"))
    assert r.refresh()["removed"] == 1


def test_auto_refresh_picks_up_new_chunks(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    r = build(store, tmp_path, auto_refresh=True)
    add_rows(store, [("tb.pdf", "Tuberculosis is treated with antibiotics.")])
    assert "Tuberculosis" in r.retrieve("tuberculosis")[0].page_content


def test_lazy_build_and_force_rebuild(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    enc = FakeSpladeEncoder()
    r = build(store, tmp_path, enc, build_on_init=False)
    assert enc.encoded_texts == 0 and r.index is None
    assert r.retrieve("heart")                     # builds on first use
    n = enc.encoded_texts
    r.refresh(force=True)
    assert enc.encoded_texts == n + len(CORPUS)


def test_query_encoder_failure_is_a_splade_error(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    r = build(store, tmp_path, BrokenEncoder())
    with pytest.raises(SpladeError, match="query encoding failed"):
        r.retrieve("heart")


def test_unwritable_index_dir_does_not_break_serving(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    blocker = tmp_path / "file"
    blocker.write_text("x")                        # a file where a dir is needed
    r = SpladeRetriever(store, FakeSpladeEncoder(), k=3, index_dir=str(blocker / "idx"))
    assert r.retrieve("heart")


def test_memory_only_mode(tmp_path, monkeypatch):
    store = make_store(tmp_path, monkeypatch)
    r = SpladeRetriever(store, FakeSpladeEncoder(), k=3, index_dir=None)
    assert r.retrieve("heart") and not (tmp_path / "idx").exists()
