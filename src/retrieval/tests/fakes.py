import hashlib
import re

import numpy as np
from scipy import sparse

VOCAB = 1024
# A tiny "expansion" table so the fake behaves like SPLADE: a query term also
# activates related terms that are not in the query text.
EXPANSION = {"heart": ["cardiac"], "kidney": ["renal"], "sugar": ["glucose"]}


def _bucket(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % VOCAB


class FakeSpladeEncoder:
    model_name = "fake/splade"
    vocab_size = VOCAB

    def __init__(self, tag="v1"):
        self.tag = tag
        self.encoded_texts = 0

    @property
    def signature(self):
        return {"model_name": self.model_name, "vocab_size": VOCAB,
                "vocab_hash": self.tag, "doc_max_length": 512,
                "doc_min_weight": 0.0}

    def _vec(self, text):
        weights = np.zeros(VOCAB, dtype=np.float32)
        for tok in re.findall(r"\w+", (text or "").lower()):
            weights[_bucket(tok)] += 1.0
            for extra in EXPANSION.get(tok, []):
                weights[_bucket(extra)] = max(weights[_bucket(extra)], 0.5)
        return weights

    def encode_documents(self, texts):
        self.encoded_texts += len(texts)
        rows = [sparse.csr_matrix(self._vec(t)) for t in texts]
        if not rows:
            return sparse.csr_matrix((0, VOCAB), dtype=np.float32)
        return sparse.vstack(rows, format="csr", dtype=np.float32)

    def encode_query(self, text):
        return sparse.csr_matrix(self._vec(text))


class BrokenEncoder(FakeSpladeEncoder):
    def encode_query(self, text):
        raise RuntimeError("model exploded")
