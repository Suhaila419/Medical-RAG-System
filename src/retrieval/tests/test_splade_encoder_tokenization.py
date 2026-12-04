"""Windowing / tokenizer behaviour of the real SpladeEncoder code.

Uses a real fast BERT tokenizer built from a local vocab file (no download, no
torch). The model forward pass is covered by test_splade_model_forward.py,
which is skipped when torch is not installed.
"""
import pytest

transformers = pytest.importorskip("transformers")

from src.retrieval.retrievers.splade_encoder import SpladeEncoder  # noqa: E402

WORDS = ["heart", "kidney", "disease", "treatment", "the", "of", "and", "sugar"]


@pytest.fixture
def encoder(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab))
    enc = SpladeEncoder(model_name="local", doc_max_length=16, query_max_length=16)
    enc._tokenizer = transformers.BertTokenizerFast(vocab_file=str(path))
    return enc


def test_short_texts_produce_one_window_each(encoder):
    windows, owner = encoder._tokenize(["heart disease", "kidney"], 16)
    assert owner == [0, 1]
    assert windows[0][0] == encoder._tokenizer.cls_token_id
    assert windows[0][-1] == encoder._tokenizer.sep_token_id


def test_long_text_is_windowed_not_truncated(encoder):
    long_text = " ".join(["heart"] * 40)  # 40 tokens >> 16
    windows, owner = encoder._tokenize(["kidney", long_text, "sugar"], 16)
    assert all(len(w) <= 16 for w in windows)
    assert owner.count(1) > 1                      # split over several windows
    assert owner == sorted(owner)                  # grouped, in order
    assert set(owner) == {0, 1, 2}
    heart = encoder._tokenizer.convert_tokens_to_ids("heart")
    assert sum(w.count(heart) for w, o in zip(windows, owner) if o == 1) == 40


def test_empty_and_non_string_inputs_do_not_crash(encoder):
    windows, owner = encoder._tokenize(["", None, "heart"], 16)
    assert owner == [0, 1, 2]


def test_constructor_validation():
    with pytest.raises(ValueError):
        SpladeEncoder(batch_size=0)
    with pytest.raises(ValueError):
        SpladeEncoder(doc_max_length=2)
    with pytest.raises(ValueError):
        SpladeEncoder(model_name="")


def test_missing_torch_gives_actionable_error(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name in ("torch", "transformers"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from src.retrieval.retrievers.splade_encoder import SpladeDependencyError
    with pytest.raises(SpladeDependencyError, match="pip install"):
        SpladeEncoder(model_name="x").load()
