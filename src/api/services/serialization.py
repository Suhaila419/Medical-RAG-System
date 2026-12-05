"""Turn pipeline documents / trace snapshots into API schema objects."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from langchain_core.documents import Document

from src.api.schemas.common import DocumentOut, Provenance, Scores, SourceInfo
from src.retrieval.debug import _PROVENANCE_FIELDS, _SCORE_FIELDS
from src.retrieval.retrievers.document_id import get_document_id

logger = logging.getLogger(__name__)

_PIPELINE_KEYS = frozenset(_SCORE_FIELDS) | frozenset(_PROVENANCE_FIELDS)


def _clean(value: Any) -> Any:
    """Make a metadata value JSON friendly without altering plain scalars."""

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    return str(value)


def split_metadata(metadata: dict[str, Any]) -> tuple[dict, Scores, Provenance]:
    """Separate stored metadata from fields the pipeline added to it."""

    stored = {
        key: _clean(value)
        for key, value in (metadata or {}).items()
        if key not in _PIPELINE_KEYS
    }
    scores = Scores(**{f: metadata.get(f) for f in Scores.model_fields})
    provenance = Provenance(
        **{f: metadata.get(f) for f in Provenance.model_fields}
    )
    return stored, scores, provenance


def source_of(metadata: dict[str, Any]) -> Any:
    """The document name of a chunk.

    Chunks written by the PDF loader carry ``file_name`` (not ``source``);
    other writers may use ``source``. Both are accepted.
    """

    return (metadata or {}).get("source") or (metadata or {}).get("file_name")


def metadata_id(metadata: dict[str, Any], id_field: str) -> str | None:
    """Value of ``id_field`` for a chunk, or None when absent/empty."""

    value = source_of(metadata) if id_field == "source" else (metadata or {}).get(id_field)
    return None if value is None or str(value) == "" else str(value)


def source_info(metadata: dict[str, Any]) -> SourceInfo:
    page = metadata.get("page", metadata.get("page_number"))
    return SourceInfo(
        source=_as_str(source_of(metadata)),
        file_id=_as_str(metadata.get("file_id")),
        page=_clean(page),
        section=_as_str(metadata.get("section")),
        chunk_index=_as_int(metadata.get("chunk_index")),
    )


def _as_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _as_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def document_to_out(doc: Document, rank: int) -> DocumentOut:
    """A document returned by the pipeline (text and metadata are real)."""

    metadata = doc.metadata or {}
    stored, scores, provenance = split_metadata(metadata)
    return DocumentOut(
        rank=rank,
        doc_id=get_document_id(doc),
        chunk_id=_as_str(metadata.get("chunk_id")),
        file_id=_as_str(metadata.get("file_id")),
        content=doc.page_content,
        content_available=True,
        source_info=source_info(metadata),
        metadata=stored,
        scores=scores,
        provenance=provenance,
    )


class ContentResolver:
    """Looks up chunk text/metadata for trace entries that only hold ids.

    The pipeline's per-stage trace records ``chunk_id``, ``file_id``, rank and
    scores, but not the text. Rather than changing the pipeline, the debug
    endpoint reads the text back from ChromaDB by ``chunk_id``. Final-stage
    documents returned by the pipeline are primed into the cache so they cost
    no lookup.
    """

    def __init__(self, chroma, batch_size: int = 100):
        self._chroma = chroma
        self._batch_size = batch_size
        self._cache: dict[str, list[Document]] = {}

    def prime(self, documents: Iterable[Document]) -> None:
        for doc in documents:
            chunk_id = (doc.metadata or {}).get("chunk_id")
            if chunk_id is None:
                continue
            stored = {
                k: v for k, v in doc.metadata.items() if k not in _PIPELINE_KEYS
            }
            self._cache.setdefault(str(chunk_id), []).append(
                Document(page_content=doc.page_content, metadata=stored)
            )

    def resolve(self, snapshots: Iterable[dict]) -> None:
        wanted = sorted(
            {
                str(s["chunk_id"])
                for s in snapshots
                if s.get("chunk_id") is not None
            }
            - set(self._cache)
        )
        for start in range(0, len(wanted), self._batch_size):
            batch = wanted[start : start + self._batch_size]
            try:
                data = self._chroma.get(
                    where={"chunk_id": {"$in": batch}},
                    include=["documents", "metadatas"],
                )
            except Exception:
                logger.warning("Could not resolve chunk text from ChromaDB.", exc_info=True)
                continue
            for text, metadata in zip(
                data.get("documents") or [], data.get("metadatas") or []
            ):
                metadata = dict(metadata or {})
                chunk_id = metadata.get("chunk_id")
                if chunk_id is not None and text is not None:
                    self._cache.setdefault(str(chunk_id), []).append(
                        Document(page_content=text, metadata=metadata)
                    )

    def _find(self, snapshot: dict) -> Document | None:
        chunk_id = snapshot.get("chunk_id")
        if chunk_id is None:
            return None
        candidates = self._cache.get(str(chunk_id)) or []
        file_id = snapshot.get("file_id")
        for doc in candidates:
            if str(doc.metadata.get("file_id")) == str(file_id):
                return doc
        return candidates[0] if candidates else None

    def snapshot_to_out(self, snapshot: dict) -> DocumentOut:
        """Trace entry -> DocumentOut. Scores come from the trace itself."""

        scores_source = {f: snapshot.get(f) for f in _SCORE_FIELDS + _PROVENANCE_FIELDS}
        _, scores, provenance = split_metadata(scores_source)
        doc = self._find(snapshot)

        if doc is None:
            chunk_id = snapshot.get("chunk_id")
            file_id = snapshot.get("file_id")
            identity = Document(
                page_content="",
                metadata={"chunk_id": chunk_id, "file_id": file_id},
            )
            return DocumentOut(
                rank=snapshot["rank"],
                doc_id=get_document_id(identity) if chunk_id is not None else None,
                chunk_id=_as_str(chunk_id),
                file_id=_as_str(file_id),
                content=None,
                content_available=False,
                scores=scores,
                provenance=provenance,
            )

        stored, _, _ = split_metadata(doc.metadata)
        return DocumentOut(
            rank=snapshot["rank"],
            doc_id=get_document_id(doc),
            chunk_id=_as_str(doc.metadata.get("chunk_id")),
            file_id=_as_str(doc.metadata.get("file_id")),
            content=doc.page_content,
            content_available=True,
            source_info=source_info(doc.metadata),
            metadata=stored,
            scores=scores,
            provenance=provenance,
        )
