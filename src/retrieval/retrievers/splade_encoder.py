"""SPLADE encoder: turns text into sparse vectors over the model's vocabulary.

SPLADE runs a masked-language-model head over the input and pools the
per-token vocabulary logits with ``max_t log(1 + relu(logit))``. The result is
a vector with one dimension per vocabulary term; most weights are zero, and the
non-zero ones include *expansion* terms that never appeared in the text.

The same encoder instance (same model, same tokenizer, same vocabulary) must
be used for documents and queries. ``signature`` captures everything that
makes two encodings comparable so an on-disk index can be validated against
the encoder that is about to query it.

Heavy imports (torch / transformers) happen lazily in ``load()`` so that
importing this module is cheap and the bm25 / vector modes never pay for it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Sequence

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)

DEFAULT_SPLADE_MODEL = "naver/splade-cocondenser-ensembledistil"


class SpladeError(RuntimeError):
    """Base class for all SPLADE related failures."""


class SpladeDependencyError(SpladeError):
    """A required third party package is missing."""


class SpladeModelError(SpladeError):
    """The SPLADE model or tokenizer could not be loaded or is incompatible."""


class SpladeIndexError(SpladeError):
    """The SPLADE index is missing, incompatible or could not be built."""


class SpladeEncoder:
    """Encode texts into SPLADE sparse vectors (``scipy.sparse.csr_matrix``)."""

    def __init__(
        self,
        model_name: str = DEFAULT_SPLADE_MODEL,
        device: str | None = None,
        batch_size: int = 8,
        doc_max_length: int = 512,
        query_max_length: int = 128,
        doc_min_weight: float = 0.0,
        query_min_weight: float = 0.0,
    ):
        if not model_name:
            raise ValueError("model_name must be a non-empty string.")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if doc_max_length < 8 or query_max_length < 8:
            raise ValueError("max_length values must be >= 8.")
        if doc_min_weight < 0 or query_min_weight < 0:
            raise ValueError("min_weight values must be >= 0.")

        self.model_name = model_name
        self.requested_device = device
        self.batch_size = batch_size
        self.doc_max_length = doc_max_length
        self.query_max_length = query_max_length
        self.doc_min_weight = doc_min_weight
        self.query_min_weight = query_min_weight

        self._lock = threading.RLock()
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._device = None
        self._vocab_size: int | None = None
        self._vocab_hash: str | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> "SpladeEncoder":
        """Load tokenizer and model once. Safe to call repeatedly."""

        if self.is_loaded:
            return self

        with self._lock:
            if self.is_loaded:
                return self

            try:
                import torch
                from transformers import AutoModelForMaskedLM, AutoTokenizer
            except ImportError as exc:
                raise SpladeDependencyError(
                    "SPLADE needs 'torch' and 'transformers'. "
                    "Install them with: pip install torch transformers"
                ) from exc

            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForMaskedLM.from_pretrained(self.model_name)
            except Exception as exc:  # network, missing files, bad name, ...
                raise SpladeModelError(
                    f"Could not load SPLADE model '{self.model_name}': {exc}"
                ) from exc

            vocab_size = int(model.config.vocab_size)
            if len(tokenizer) > vocab_size:
                raise SpladeModelError(
                    f"Tokenizer for '{self.model_name}' has {len(tokenizer)} "
                    f"tokens but the model head only has {vocab_size} outputs."
                )

            device = self.requested_device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            try:
                model.to(device)
            except Exception as exc:
                raise SpladeModelError(
                    f"Could not move SPLADE model to device '{device}': {exc}"
                ) from exc
            model.eval()

            if not getattr(tokenizer, "is_fast", False):
                logger.warning(
                    "SPLADE tokenizer is not a fast tokenizer; chunks longer "
                    "than %d tokens will be truncated instead of windowed.",
                    self.doc_max_length,
                )

            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._vocab_size = vocab_size
            self._vocab_hash = self._hash_vocab(tokenizer.get_vocab())
            logger.info(
                "Loaded SPLADE model %s on %s (vocab=%d).",
                self.model_name,
                device,
                vocab_size,
            )
        return self

    @staticmethod
    def _hash_vocab(vocab: dict[str, int]) -> str:
        payload = json.dumps(sorted(vocab.items()), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Identity: what makes two encodings comparable
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        self.load()
        return int(self._vocab_size)

    @property
    def signature(self) -> dict:
        """Everything an index must match for its vectors to be comparable."""

        self.load()
        return {
            "model_name": self.model_name,
            "vocab_size": int(self._vocab_size),
            "vocab_hash": self._vocab_hash,
            "doc_max_length": self.doc_max_length,
            "doc_min_weight": self.doc_min_weight,
        }

    # ------------------------------------------------------------------
    # Tokenization (no torch needed)
    # ------------------------------------------------------------------

    def _tokenize(
        self,
        texts: Sequence[str],
        max_length: int,
    ) -> tuple[list[list[int]], list[int]]:
        """Return ``(windows, owner)``.

        ``windows`` are token-id lists of at most ``max_length`` tokens
        (special tokens included). A text that is longer than ``max_length`` is
        split into several consecutive windows so no content is silently
        dropped; ``owner[i]`` is the index of the text window ``i`` came from.
        """

        tokenizer = self._tokenizer
        texts = [t if isinstance(t, str) else "" for t in texts]

        if not getattr(tokenizer, "is_fast", False):
            encoded = tokenizer(
                texts,
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            return [list(ids) for ids in encoded["input_ids"]], list(
                range(len(texts))
            )

        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            stride=0,
            return_overflowing_tokens=True,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        windows = [list(ids) for ids in encoded["input_ids"]]
        owner = encoded.get("overflow_to_sample_mapping")
        if owner is None:
            if len(windows) != len(texts):
                raise SpladeModelError(
                    "Tokenizer returned overflow windows without a sample "
                    "mapping; cannot attribute windows to texts."
                )
            owner = list(range(len(texts)))
        return windows, [int(o) for o in owner]

    # ------------------------------------------------------------------
    # Model forward pass
    # ------------------------------------------------------------------

    def _encode_windows(
        self,
        windows: list[list[int]],
        min_weight: float,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Run the model on token windows -> ``(term_ids, weights)`` each."""

        torch = self._torch
        model = self._model
        device = self._device
        pad_id = self._tokenizer.pad_token_id or 0

        # Length-sorted batching keeps padding (and memory) small.
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(
            windows
        )

        for start in range(0, len(order), self.batch_size):
            batch_indices = order[start : start + self.batch_size]
            longest = max(len(windows[i]) for i in batch_indices)

            input_ids = torch.full(
                (len(batch_indices), longest), pad_id, dtype=torch.long
            )
            attention_mask = torch.zeros_like(input_ids)
            for row, window_index in enumerate(batch_indices):
                ids = windows[window_index]
                input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                attention_mask[row, : len(ids)] = 1

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits  # (batch, seq, vocab)

                # SPLADE activation: log(1 + relu(x)), padding masked out,
                # max-pooled over the sequence. In-place to avoid copies of
                # the (batch, seq, vocab) tensor.
                logits.relu_().log1p_()
                logits.mul_(attention_mask.unsqueeze(-1).to(logits.dtype))
                pooled = logits.amax(dim=1).float().cpu().numpy()

            for row, window_index in enumerate(batch_indices):
                vector = pooled[row]
                term_ids = np.flatnonzero(vector > min_weight)
                results[window_index] = (
                    term_ids.astype(np.int32),
                    vector[term_ids].astype(np.float32),
                )

        return results  # type: ignore[return-value]

    def _encode(
        self,
        texts: Sequence[str],
        max_length: int,
        min_weight: float,
    ) -> sparse.csr_matrix:
        self.load()
        vocab_size = int(self._vocab_size)

        if len(texts) == 0:
            return sparse.csr_matrix((0, vocab_size), dtype=np.float32)

        with self._lock:
            windows, owner = self._tokenize(texts, max_length)
            window_vectors = self._encode_windows(windows, min_weight)

        windows_of: list[list[int]] = [[] for _ in range(len(texts))]
        for window_index, text_index in enumerate(owner):
            windows_of[text_index].append(window_index)

        indptr = [0]
        all_indices: list[np.ndarray] = []
        all_data: list[np.ndarray] = []

        for text_windows in windows_of:
            if len(text_windows) == 1:
                term_ids, weights = window_vectors[text_windows[0]]
            elif not text_windows:
                term_ids = np.empty(0, dtype=np.int32)
                weights = np.empty(0, dtype=np.float32)
            else:
                # A text split across windows: element-wise max, which is the
                # same pooling SPLADE already applies across tokens.
                merged = np.zeros(vocab_size, dtype=np.float32)
                for window_index in text_windows:
                    ids, vals = window_vectors[window_index]
                    merged[ids] = np.maximum(merged[ids], vals)
                term_ids = np.flatnonzero(merged).astype(np.int32)
                weights = merged[term_ids]

            all_indices.append(term_ids)
            all_data.append(weights)
            indptr.append(indptr[-1] + len(term_ids))

        return sparse.csr_matrix(
            (
                np.concatenate(all_data)
                if all_data
                else np.empty(0, dtype=np.float32),
                np.concatenate(all_indices)
                if all_indices
                else np.empty(0, dtype=np.int32),
                np.asarray(indptr, dtype=np.int64),
            ),
            shape=(len(texts), vocab_size),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Public encoding API
    # ------------------------------------------------------------------

    def encode_documents(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Encode document chunks -> ``(len(texts), vocab_size)`` CSR matrix."""

        return self._encode(texts, self.doc_max_length, self.doc_min_weight)

    def encode_query(self, text: str) -> sparse.csr_matrix:
        """Encode one query -> ``(1, vocab_size)`` CSR matrix."""

        return self._encode(
            [text or ""], self.query_max_length, self.query_min_weight
        )

    def describe_query(
        self,
        text: str,
        top_n: int = 20,
    ) -> list[tuple[str, float]]:
        """Return the highest weighted vocabulary terms for a query.

        Useful for debugging: shows which expansion terms SPLADE added.
        """

        vector = self.encode_query(text)
        if vector.nnz == 0:
            return []
        term_ids = vector.indices
        weights = vector.data
        top = np.argsort(weights)[::-1][:top_n]
        tokens = self._tokenizer.convert_ids_to_tokens(
            [int(term_ids[i]) for i in top]
        )
        return [(tok, float(weights[i])) for tok, i in zip(tokens, top)]
