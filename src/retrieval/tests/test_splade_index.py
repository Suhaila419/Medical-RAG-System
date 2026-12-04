import numpy as np
import pytest
from scipy import sparse

from src.retrieval.retrievers.splade_encoder import SpladeIndexError
from src.retrieval.retrievers.splade_index import INDEX_FILE_NAME, SpladeIndex

SIG = {"model_name": "m", "vocab_size": 6, "vocab_hash": "h",
       "doc_max_length": 512, "doc_min_weight": 0.0}


def rows(*dense):
    return sparse.csr_matrix(np.array(dense, dtype=np.float32))


def encode_factory(table, calls=None):
    def encode(ids):
        if calls is not None:
            calls.append(list(ids))
        return rows(*[table[i] for i in ids])
    return encode


TABLE = {
    "a": [1, 0, 0, 0, 0, 0],
    "b": [0, 2, 0, 0, 0, 0],
    "c": [1, 1, 0, 0, 0, 0],
    "d": [0, 0, 0, 0, 0, 3],
}


def build(ids):
    idx, _ = SpladeIndex.empty(SIG).synchronized(ids, encode_factory(TABLE))
    return idx


def test_search_ranks_by_dot_product_and_drops_zero_scores():
    idx = build(["a", "b", "c", "d"])
    q = rows([1, 2, 0, 0, 0, 0])  # scores: a=1, b=4, c=3, d=0
    hits = idx.search(q, k=10)
    assert [h for h, _ in hits] == ["b", "c", "a"]  # d shares no term -> dropped
    assert hits[0][1] == pytest.approx(4.0)
    assert idx.search(q, k=1)[0][0] == "b"
    assert idx.search(rows([0, 0, 0, 0, 0, 0]), k=5) == []


def test_min_score_threshold():
    idx = build(["a", "b", "c"])
    hits = idx.search(rows([1, 2, 0, 0, 0, 0]), k=10, min_score=1.5)
    assert [h for h, _ in hits] == ["b", "c"]


def test_ties_are_broken_deterministically_by_row_order():
    idx = build(["a", "b", "c"])  # query [1,1]: a=1, b=2, c=2
    for _ in range(3):
        assert [h for h, _ in idx.search(rows([1, 1, 0, 0, 0, 0]), k=3)] == ["b", "c", "a"]


def test_sync_only_encodes_new_and_drops_removed():
    idx = build(["a", "b", "c"])
    calls = []
    new, stats = idx.synchronized(["b", "c", "d"], encode_factory(TABLE, calls))
    assert calls == [["d"]]
    assert stats == {"added": 1, "removed": 1, "unchanged": 2}
    assert set(new.ids) == {"b", "c", "d"}
    # rows still line up with their ids after removal + append
    assert new.search(rows([0, 0, 0, 0, 0, 1]), k=3)[0][0] == "d"
    assert new.search(rows([0, 1, 0, 0, 0, 0]), k=1)[0][0] in {"b", "c"}
    # original is untouched (immutability)
    assert set(idx.ids) == {"a", "b", "c"}


def test_sync_noop_returns_same_object():
    idx = build(["a", "b"])
    same, stats = idx.synchronized(["b", "a"], encode_factory(TABLE))
    assert same is idx and stats["added"] == stats["removed"] == 0


def test_dimension_mismatch_is_a_clear_error():
    idx = build(["a"])
    with pytest.raises(SpladeIndexError, match="different SPLADE vocabularies"):
        idx.search(sparse.csr_matrix(np.ones((1, 9), dtype=np.float32)), k=1)


def test_save_load_roundtrip(tmp_path):
    idx = build(["a", "b", "c"])
    idx.save(tmp_path)
    loaded = SpladeIndex.load(tmp_path, SIG)
    assert loaded is not None and loaded.ids == idx.ids
    assert (loaded.matrix != idx.matrix).nnz == 0
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("key,value", [
    ("model_name", "other"), ("vocab_hash", "zzz"), ("doc_max_length", 128)])
def test_incompatible_signature_is_rejected(tmp_path, key, value, caplog):
    build(["a"]).save(tmp_path)
    assert SpladeIndex.load(tmp_path, {**SIG, key: value}) is None
    assert key in caplog.text


def test_missing_and_corrupt_files_return_none(tmp_path):
    assert SpladeIndex.load(tmp_path, SIG) is None
    (tmp_path / INDEX_FILE_NAME).write_bytes(b"not an npz")
    assert SpladeIndex.load(tmp_path, SIG) is None
