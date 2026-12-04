"""End-to-end check of the real transformer forward pass + SPLADE pooling.

Needs torch; skipped otherwise. Builds a tiny randomly-initialised BERT MLM
locally (no download) so it runs in seconds.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.retrieval.retrievers.splade_encoder import SpladeEncoder  # noqa: E402

WORDS = ["heart", "kidney", "disease", "treatment", "the", "of", "and", "sugar"]


@pytest.fixture
def model_dir(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=16,
                                  num_hidden_layers=1, num_attention_heads=2,
                                  intermediate_size=32, max_position_embeddings=64)
    torch.manual_seed(0)
    transformers.BertForMaskedLM(cfg).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    return str(tmp_path)


def make(model_dir, **kw):
    return SpladeEncoder(model_name=model_dir, device="cpu", batch_size=2,
                         doc_max_length=16, query_max_length=16, **kw)


def test_shapes_nonnegative_and_signature(model_dir):
    enc = make(model_dir)
    docs = enc.encode_documents(["heart disease", "kidney of the sugar", ""])
    assert docs.shape == (3, enc.vocab_size)
    assert (docs.data > 0).all()
    assert enc.encode_query("heart").shape == (1, enc.vocab_size)
    assert enc.signature["vocab_size"] == enc.vocab_size


def test_batching_does_not_change_results(model_dir):
    texts = ["heart disease", "kidney", "the sugar of the heart and kidney disease"]
    a = make(model_dir).encode_documents(texts).toarray()
    enc = make(model_dir)
    b = np.vstack([enc.encode_documents([t]).toarray() for t in texts])
    assert np.allclose(a, b, atol=1e-5)


def test_long_text_windows_are_max_merged(model_dir):
    enc = make(model_dir)
    long_text = " ".join(["heart"] * 40)
    merged = enc.encode_documents([long_text]).toarray()[0]
    windows, _ = enc._tokenize([long_text], 16)
    per_window = [enc._encode_windows([w], 0.0)[0] for w in windows]
    expected = np.zeros_like(merged)
    for ids, vals in per_window:
        expected[ids] = np.maximum(expected[ids], vals)
    assert np.allclose(merged, expected, atol=1e-6)
