"""In-memory SPLADE index with on-disk persistence and incremental sync.

The index is a ``(n_docs, vocab_size)`` CSR matrix plus the list of Chroma
record ids that label its rows. It stores *no text and no metadata*: those stay
in ChromaDB (the single source of truth) and are fetched by id for the few
documents that are actually returned.

``SpladeIndex`` objects are treated as immutable. Syncing returns a new index,
which lets the retriever swap the reference atomically while queries are
running against the old one.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
import numpy as np
from scipy import sparse
from src.retrieval.retrievers.splade_encoder import SpladeIndexError

logger = logging.getLogger(__name__)

INDEX_FORMAT_VERSION = 1
INDEX_FILE_NAME = "splade_index.npz"


class SpladeIndex:
    def __init__(
        self,
        ids: Sequence[str],
        matrix: sparse.csr_matrix,
        signature: dict,
    ):
        if matrix.shape[0] != len(ids):
            raise SpladeIndexError(
                f"Index has {len(ids)} ids but {matrix.shape[0]} matrix rows."
            )
        self.ids: list[str] = list(ids)
        self.matrix: sparse.csr_matrix = matrix.tocsr()
        self.signature: dict = dict(signature)
        self._id_set = frozenset(self.ids)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def empty(cls, signature: dict) -> "SpladeIndex":
        vocab_size = int(signature["vocab_size"])
        return cls(
            ids=[],
            matrix=sparse.csr_matrix((0, vocab_size), dtype=np.float32),
            signature=signature,
        )

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def id_set(self) -> frozenset[str]:
        return self._id_set

    # ------------------------------------------------------------------
    # Incremental sync
    # ------------------------------------------------------------------

    def synchronized(
        self,
        current_ids: Sequence[str],
        encode_ids: Callable[[list[str]], sparse.csr_matrix],
    ) -> tuple["SpladeIndex", dict]:
        """Return an index that matches ``current_ids``.

        Rows for ids that disappeared are dropped, rows for new ids are
        encoded via ``encode_ids`` and appended, and rows that are already
        present are reused as is. ``self`` is returned unchanged when there is
        nothing to do.
        """

        current_set = set(current_ids)
        keep_positions = [
            position
            for position, doc_id in enumerate(self.ids)
            if doc_id in current_set
        ]
        removed = len(self.ids) - len(keep_positions)
        missing = [doc_id for doc_id in current_ids if doc_id not in self._id_set]
        # Preserve order but drop accidental duplicates in the input.
        missing = list(dict.fromkeys(missing))

        stats = {
            "added": len(missing),
            "removed": removed,
            "unchanged": len(keep_positions),
        }
        if not missing and not removed:
            return self, stats

        kept_matrix = self.matrix[keep_positions] if removed else self.matrix
        kept_ids = [self.ids[position] for position in keep_positions]

        blocks = [kept_matrix]
        if missing:
            new_matrix = encode_ids(missing)
            if new_matrix.shape != (len(missing), kept_matrix.shape[1]):
                raise SpladeIndexError(
                    "Encoder returned a matrix of shape "
                    f"{new_matrix.shape}, expected "
                    f"{(len(missing), kept_matrix.shape[1])}."
                )
            blocks.append(new_matrix)

        matrix = sparse.vstack(blocks, format="csr", dtype=np.float32)
        return SpladeIndex(kept_ids + missing, matrix, self.signature), stats

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: sparse.spmatrix | np.ndarray,
        k: int,
        min_score: float = 0.0,
    ) -> list[tuple[str, float]]:
        """Top-``k`` ``(record_id, score)`` by SPLADE dot product.

        Documents whose score is not strictly above ``min_score`` are dropped.
        With the default ``0.0`` that removes documents sharing no (expanded)
        term with the query, which would otherwise receive undeserved RRF
        credit.
        """

        if k <= 0 or len(self) == 0:
            return []

        if sparse.issparse(query_vector):
            dense_query = np.asarray(query_vector.todense()).ravel()
        else:
            dense_query = np.asarray(query_vector).ravel()

        if dense_query.shape[0] != self.matrix.shape[1]:
            raise SpladeIndexError(
                f"Query vector has {dense_query.shape[0]} dimensions but the "
                f"index has {self.matrix.shape[1]}. The query encoder and the "
                "index were built with different SPLADE vocabularies."
            )
        if not dense_query.any():
            return []

        scores = np.asarray(
            self.matrix.dot(dense_query.astype(np.float32, copy=False))
        ).ravel()

        k = min(k, scores.size)
        if k == scores.size:
            candidates = np.arange(scores.size)
        else:
            candidates = np.argpartition(scores, -k)[-k:]

        # Highest score first; ties broken by row position for determinism.
        order = np.lexsort((candidates, -scores[candidates]))
        results: list[tuple[str, float]] = []
        for position in candidates[order]:
            score = float(scores[position])
            if not np.isfinite(score) or score <= min_score:
                continue
            results.append((self.ids[int(position)], score))
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str | os.PathLike) -> Path:
        """Atomically write the index to ``directory``."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / INDEX_FILE_NAME

        fd, tmp_name = tempfile.mkstemp(
            dir=directory, prefix=".splade_index_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez(
                    handle,
                    format_version=np.asarray(INDEX_FORMAT_VERSION),
                    signature=np.asarray(json.dumps(self.signature)),
                    ids=np.asarray(self.ids, dtype=str),
                    data=self.matrix.data,
                    indices=self.matrix.indices,
                    indptr=self.matrix.indptr,
                    shape=np.asarray(self.matrix.shape, dtype=np.int64),
                )
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(
        cls,
        directory: str | os.PathLike,
        expected_signature: dict,
    ) -> "SpladeIndex | None":
        """Load a saved index, or return ``None`` if it cannot be trusted.

        ``None`` (with a log message saying why) is returned when the file is
        absent, unreadable, from another format version, or was built with a
        different model / vocabulary / max length. The caller then rebuilds.
        """

        path = Path(directory) / INDEX_FILE_NAME
        if not path.exists():
            return None

        try:
            with np.load(path, allow_pickle=False) as archive:
                version = int(archive["format_version"])
                stored_signature = json.loads(str(archive["signature"]))
                ids = [str(x) for x in archive["ids"].tolist()]
                shape = tuple(int(x) for x in archive["shape"])
                matrix = sparse.csr_matrix(
                    (archive["data"], archive["indices"], archive["indptr"]),
                    shape=shape,
                    dtype=np.float32,
                )
        except Exception as exc:
            logger.warning(
                "SPLADE index at %s is unreadable (%s); it will be rebuilt.",
                path,
                exc,
            )
            return None

        if version != INDEX_FORMAT_VERSION:
            logger.warning(
                "SPLADE index at %s has format version %s (expected %s); "
                "it will be rebuilt.",
                path,
                version,
                INDEX_FORMAT_VERSION,
            )
            return None

        if stored_signature != expected_signature:
            differing = sorted(
                key
                for key in set(stored_signature) | set(expected_signature)
                if stored_signature.get(key) != expected_signature.get(key)
            )
            logger.warning(
                "SPLADE index at %s was built with a different encoder "
                "configuration (differs in: %s); it will be rebuilt.",
                path,
                ", ".join(differing),
            )
            return None

        try:
            return cls(ids, matrix, stored_signature)
        except SpladeIndexError as exc:
            logger.warning(
                "SPLADE index at %s is inconsistent (%s); it will be rebuilt.",
                path,
                exc,
            )
            return None
