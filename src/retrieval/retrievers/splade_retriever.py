import logging
import re
import threading
from pathlib import Path
from time import perf_counter

from langchain_core.documents import Document

from src.indexing.loaders.settings import settings
from src.retrieval.retrievers.splade_encoder import (
    SpladeEncoder,
    SpladeError,
    SpladeIndexError,
)
from src.retrieval.retrievers.splade_index import SpladeIndex

logger = logging.getLogger(__name__)


def _safe_path_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "default"


class SpladeRetriever:
    """Sparse lexical-and-expansion retrieval over the existing Chroma chunks.

    It follows the same contract as ``Bm25Retriever`` / ``VectorRetriever``:
    ``retrieve(query, k) -> list[Document]`` with provenance metadata
    (``from_splade``, ``splade_rank``, ``splade_score``).

    No chunking or metadata logic is duplicated: the chunks that were indexed
    into ChromaDB are the corpus. The SPLADE vectors are computed from those
    chunks once, cached on disk, and kept in sync by Chroma record id.
    Text and metadata for returned hits are always read back from Chroma, so
    they are never stale or duplicated.
    """

    def __init__(
        self,
        vector_store,
        encoder: SpladeEncoder,
        k: int | None = None,
        min_score: float = 0.0,
        index_dir: str | None = None,
        auto_refresh: bool = False,
        fetch_batch_size: int = 256,
        build_on_init: bool = True,
    ):
        # Accept the project's VectorStore wrapper (like the other retrievers)
        # or a bare Chroma object.
        if hasattr(vector_store, "get_vector_store"):
            self.chroma = vector_store.get_vector_store()
            collection_name = getattr(vector_store, "collection_name", None)
        else:
            self.chroma = vector_store
            collection_name = getattr(vector_store, "_collection_name", None)

        self.encoder = encoder
        self.k = settings.TOP_K if k is None else k
        self.min_score = min_score
        self.auto_refresh = auto_refresh
        self.fetch_batch_size = max(1, fetch_batch_size)

        self._index_path: Path | None = None
        if index_dir:
            self._index_path = (
                Path(index_dir)
                / _safe_path_part(collection_name or "default")
                / _safe_path_part(encoder.model_name)
            )

        self._index: SpladeIndex | None = None
        self._refresh_lock = threading.RLock()
        self._warned_missing = False

        if build_on_init:
            self.refresh()

    @classmethod
    def from_config(
        cls,
        vector_store,
        config,
        encoder: SpladeEncoder | None = None,
        build_on_init: bool = True,
    ) -> "SpladeRetriever":
        """Build from a ``RetrievalConfig`` (optionally with a custom encoder)."""

        if encoder is None:
            encoder = SpladeEncoder(
                model_name=config.splade_model_name,
                device=config.splade_device,
                batch_size=config.splade_batch_size,
                doc_max_length=config.splade_doc_max_length,
                query_max_length=config.splade_query_max_length,
                doc_min_weight=config.splade_doc_min_weight,
            )
        return cls(
            vector_store=vector_store,
            encoder=encoder,
            k=config.splade_candidate_k,
            min_score=config.splade_min_score,
            index_dir=config.splade_index_dir,
            auto_refresh=config.splade_auto_refresh,
            build_on_init=build_on_init,
        )

    # ------------------------------------------------------------------
    # Index maintenance
    # ------------------------------------------------------------------

    @property
    def index(self) -> SpladeIndex | None:
        return self._index

    def _list_chroma_ids(self) -> list[str]:
        try:
            data = self.chroma.get(include=[])
        except Exception as exc:
            raise SpladeIndexError(
                f"Could not list documents in ChromaDB: {exc}"
            ) from exc
        return list(data.get("ids") or [])

    def _encode_ids(self, ids: list[str]):
        """Fetch chunk text for ``ids`` from Chroma and encode it."""

        from scipy import sparse

        blocks = []
        total = len(ids)
        for start in range(0, total, self.fetch_batch_size):
            batch_ids = ids[start : start + self.fetch_batch_size]
            try:
                data = self.chroma.get(ids=batch_ids, include=["documents"])
            except Exception as exc:
                raise SpladeIndexError(
                    f"Could not read documents from ChromaDB: {exc}"
                ) from exc

            text_by_id = dict(
                zip(data.get("ids") or [], data.get("documents") or [])
            )
            # Chroma does not guarantee result order; align to ``batch_ids``.
            texts = [text_by_id.get(doc_id) or "" for doc_id in batch_ids]
            blocks.append(self.encoder.encode_documents(texts))

            done = min(start + self.fetch_batch_size, total)
            if total > self.fetch_batch_size:
                logger.info("SPLADE indexing: %d/%d chunks encoded.", done, total)

        return sparse.vstack(blocks, format="csr")

    def refresh(self, force: bool = False) -> dict:
        """Bring the SPLADE index in line with the current ChromaDB contents.

        Only chunks that are new since the last refresh are encoded; chunks
        that were deleted are dropped. ``force=True`` re-encodes everything.
        Returns ``{"added", "removed", "unchanged", "total", "seconds"}``.
        """

        with self._refresh_lock:
            start = perf_counter()
            signature = self.encoder.signature  # loads the model if needed

            index = None if force else self._index
            if index is None and not force and self._index_path is not None:
                index = SpladeIndex.load(self._index_path, signature)
                if index is not None:
                    logger.info(
                        "Loaded SPLADE index (%d chunks) from %s.",
                        len(index),
                        self._index_path,
                    )
            if index is None:
                index = SpladeIndex.empty(signature)

            current_ids = self._list_chroma_ids()
            new_index, stats = index.synchronized(current_ids, self._encode_ids)

            if self._index_path is not None and (
                stats["added"] or stats["removed"]
            ):
                try:
                    new_index.save(self._index_path)
                except OSError as exc:
                    # Persistence is an optimisation; serving must continue.
                    logger.warning(
                        "Could not persist SPLADE index to %s: %s",
                        self._index_path,
                        exc,
                    )

            self._index = new_index
            self._warned_missing = False
            stats["total"] = len(new_index)
            stats["seconds"] = round(perf_counter() - start, 3)
            logger.info("SPLADE index refreshed: %s", stats)
            return stats

    def _refresh_if_changed(self) -> None:
        current_ids = frozenset(self._list_chroma_ids())
        if self._index is None or current_ids != self._index.id_set:
            self.refresh()

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _fetch_documents(self, hits: list[tuple[str, float]]) -> list[Document]:
        ids = [doc_id for doc_id, _ in hits]
        try:
            data = self.chroma.get(ids=ids, include=["documents", "metadatas"])
        except Exception as exc:
            raise SpladeIndexError(
                f"Could not read SPLADE hits from ChromaDB: {exc}"
            ) from exc

        by_id = {
            doc_id: (text, metadata)
            for doc_id, text, metadata in zip(
                data.get("ids") or [],
                data.get("documents") or [],
                data.get("metadatas") or [],
            )
        }

        documents: list[Document] = []
        for doc_id, score in hits:
            found = by_id.get(doc_id)
            if found is None or found[0] is None:
                # Deleted from Chroma after the last refresh.
                if not self._warned_missing:
                    logger.warning(
                        "SPLADE index references chunks that are no longer in "
                        "ChromaDB; call refresh() or enable auto_refresh."
                    )
                    self._warned_missing = True
                continue

            text, metadata = found
            metadata = dict(metadata or {})
            metadata.update(
                {
                    "splade_score": float(score),
                    "from_splade": True,
                    "splade_rank": len(documents) + 1,
                }
            )
            documents.append(Document(page_content=text, metadata=metadata))
        return documents

    def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        candidate_k = self.k if k is None else k
        if not query or not query.strip() or candidate_k <= 0:
            return []

        if self._index is None:
            self.refresh()
        elif self.auto_refresh:
            self._refresh_if_changed()

        index = self._index  # local reference: refresh() swaps, never mutates
        if index is None or len(index) == 0:
            return []

        try:
            query_vector = self.encoder.encode_query(query)
        except SpladeError:
            raise
        except Exception as exc:
            raise SpladeError(f"SPLADE query encoding failed: {exc}") from exc

        hits = index.search(query_vector, candidate_k, self.min_score)
        if not hits:
            return []
        return self._fetch_documents(hits)
