"""Document upload and management, built on the *existing* indexing pipeline.

Nothing here loads, cleans, splits, embeds or stores text itself. Indexing is
one call to ``DocumentProcessor.document_processing_pipeline`` with the
``VectorStore`` that the retriever already uses (so the embedding model and the
ChromaDB handle are shared, never re-created). This service adds what the
pipeline does not do:

* upload validation and safe, streamed storage of the PDF,
* a deterministic, content based file name, so that ``file_id`` (which the
  pipeline derives from the file *name*) is stable and unique per document,
* duplicate detection (the pipeline silently stores nothing for a repeat),
* verification of what was actually stored (the pipeline returns no counts),
* deletion by exact record ids, and
* refreshing the BM25 / SPLADE indexes so changes are searchable immediately.

Why the file name matters: ``PDFLoader`` sets ``file_id = sha256(file name)``
and ``version_id = sha256(file bytes)``. Files are therefore stored as
``<first 16 hex of content hash>_<sanitised original name>.pdf``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO

from src.api.config import ApiSettings
from src.api.schemas.documents import (
    DeleteResponse,
    DocumentDetail,
    DocumentDetailResponse,
    DocumentInfo,
    DocumentListResponse,
    IndexRefreshItem,
    UploadResponse,
)
from src.api.schemas.evaluation import ChunkSummary
from src.api.services.errors import (
    IndexingError,
    InvalidRequestError,
    NotFoundError,
    PayloadTooLargeError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
)
from src.api.services.retrieval_service import RetrievalService
from src.api.services.serialization import source_of

logger = logging.getLogger(__name__)

PDF_CONTENT_TYPES = frozenset({"application/pdf", "application/x-pdf"})
_HASH_PREFIX = re.compile(r"^[0-9a-f]{16}_")
_READ_BLOCK = 1024 * 1024
_DELETE_BATCH = 500
_NO_TEXT_MESSAGE = (
    "No text could be extracted from this PDF (it looks like a scanned or "
    "image-only document), so there is nothing to index."
)


class DocumentService:
    """Upload, list, inspect and delete indexed PDF documents."""

    def __init__(
        self,
        vector_store: Any,
        retrieval_service: RetrievalService,
        settings: ApiSettings | None = None,
        processor: Any | None = None,
    ):
        """
        Args:
            vector_store: the project's ``VectorStore`` wrapper - the same
                object the ``Retriever`` was built with.
            retrieval_service: used to refresh the BM25 / SPLADE indexes.
            settings: storage directory and size limit.
            processor: a ``DocumentProcessor``; built lazily when omitted.
        """

        self.vector_store = vector_store
        self.chroma = vector_store.get_vector_store()
        self.rs = retrieval_service
        self.settings = settings or ApiSettings.from_env()

        self.documents_dir = Path(self.settings.documents_dir).resolve()
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self._incoming_dir = self.documents_dir / ".incoming"
        self._incoming_dir.mkdir(exist_ok=True)

        # One writer at a time: indexing and deleting must not interleave.
        self._index_lock = threading.RLock()

        self._processor = processor
        self._processor_error: str | None = None
        if processor is None:
            self._processor, self._processor_error = self._load_processor()
            if self._processor_error:
                logger.warning("Indexing pipeline unavailable: %s", self._processor_error)

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    @staticmethod
    def _load_processor() -> tuple[Any | None, str | None]:
        try:
            from src.indexing.processor import DocumentProcessor

            return DocumentProcessor(), None
        except Exception as exc:  # ImportError and anything a heavy import raises
            return None, f"{type(exc).__name__}: {exc}"

    def status(self) -> dict[str, Any]:
        """For /health: is uploading possible, and what is stored."""

        return {
            "ok": self._processor is not None,
            "error": self._processor_error,
            "max_upload_mb": self.settings.max_upload_mb,
        }

    def _require_processor(self) -> Any:
        if self._processor is None:
            raise ServiceUnavailableError(
                "The indexing pipeline could not be imported, so documents "
                f"cannot be indexed ({self._processor_error})."
            )
        return self._processor

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def sanitize_filename(filename: str | None) -> str:
        """Safe base name ending in ``.pdf`` (no directories, no odd characters)."""

        base = (filename or "").replace("\\", "/").split("/")[-1].strip()
        if not base.lower().endswith(".pdf"):
            raise UnsupportedMediaTypeError("Only files with a .pdf extension are accepted.")
        stem = base[:-4]
        stem = re.sub(r"[^\w.\- ]+", "_", stem)
        stem = re.sub(r"\s+", "_", stem).strip(" ._")[:100]
        if not stem:
            raise InvalidRequestError("The file name is empty.")
        return f"{stem}.pdf"

    @staticmethod
    def _check_content_type(content_type: str | None) -> None:
        declared = (content_type or "").split(";")[0].strip().lower()
        if declared not in PDF_CONTENT_TYPES:
            raise UnsupportedMediaTypeError(
                f"Unsupported content type {declared or '(none)'!r}; expected application/pdf."
            )

    def _stream_to_temp(self, stream: BinaryIO) -> tuple[Path, str, int]:
        """Copy the upload to disk in blocks, hashing and size-checking as it goes."""

        fd, tmp_name = tempfile.mkstemp(dir=self._incoming_dir, suffix=".part")
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, "wb") as out:
                while True:
                    block = stream.read(_READ_BLOCK)
                    if not block:
                        break
                    if size == 0 and b"%PDF-" not in block[:1024]:
                        raise UnsupportedMediaTypeError(
                            "The file content is not a PDF (missing %PDF header)."
                        )
                    size += len(block)
                    if size > self.settings.max_upload_bytes:
                        raise PayloadTooLargeError(
                            f"The file exceeds the {self.settings.max_upload_mb} MB upload limit."
                        )
                    hasher.update(block)
                    out.write(block)
            if size == 0:
                raise InvalidRequestError("The uploaded file is empty.")
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path, hasher.hexdigest(), size

    @staticmethod
    def _validate_pdf(path: Path) -> None:
        """The file must open as a readable, unencrypted PDF with pages."""

        try:
            import pymupdf  # already a dependency of the project's PDF loader
        except ImportError as exc:  # pragma: no cover
            raise ServiceUnavailableError("PyMuPDF is not installed.") from exc

        try:
            with pymupdf.open(path) as pdf:
                if pdf.needs_pass:
                    raise InvalidRequestError("Password-protected PDFs are not supported.")
                if len(pdf) == 0:
                    raise InvalidRequestError("The PDF has no pages.")
        except InvalidRequestError:
            raise
        except Exception:
            raise InvalidRequestError("The file is not a valid, readable PDF.") from None

    @staticmethod
    def _has_extractable_text(path: Path) -> bool:
        """True if any page has selectable text. Used only to explain a failure."""

        try:
            import pymupdf

            with pymupdf.open(path) as pdf:
                return any(page.get_text().strip() for page in pdf)
        except Exception:
            return True  # cannot tell: do not claim "no text"

    # ------------------------------------------------------------------
    # ChromaDB access (exact, id based)
    # ------------------------------------------------------------------

    @staticmethod
    def _legacy_document_id(metadata: dict[str, Any]) -> str | None:
        """Document id for chunks that carry no ``file_id``.

        Same rule the project's ``update_document`` uses for legacy chunks:
        sha256 of the base file name.
        """

        name = source_of(metadata)
        if not name:
            return None
        return hashlib.sha256(Path(str(name)).name.encode("utf-8")).hexdigest()

    def _document_id_of(self, metadata: dict[str, Any]) -> str | None:
        file_id = metadata.get("file_id")
        return str(file_id) if file_id else self._legacy_document_id(metadata)

    def _group_all(self) -> tuple[dict[str, list[tuple[str, dict]]], int]:
        """Every chunk grouped by document id, plus the count of unidentifiable chunks."""

        data = self.chroma.get(include=["metadatas"])
        groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        unidentified = 0
        for record_id, metadata in zip(data.get("ids") or [], data.get("metadatas") or []):
            metadata = metadata or {}
            document_id = self._document_id_of(metadata)
            if document_id is None:
                unidentified += 1
            else:
                groups[document_id].append((record_id, metadata))
        return groups, unidentified

    def _records_for(self, document_id: str) -> list[tuple[str, dict]]:
        """Chunks that belong to exactly this document."""

        data = self.chroma.get(where={"file_id": document_id}, include=["metadatas"])
        records = list(zip(data.get("ids") or [], data.get("metadatas") or []))
        if records:
            return [(rid, md or {}) for rid, md in records]
        # Legacy chunks without file_id: fall back to the project's own rule.
        groups, _ = self._group_all()
        return groups.get(document_id, [])

    def _find_by_content_hash(self, content_hash: str) -> str | None:
        data = self.chroma.get(
            where={"version_id": content_hash}, limit=1, include=["metadatas"]
        )
        metadatas = data.get("metadatas") or []
        if not metadatas:
            return None
        return self._document_id_of(metadatas[0] or {})

    # ------------------------------------------------------------------
    # Shaping
    # ------------------------------------------------------------------

    @staticmethod
    def _display_name(metadata: dict[str, Any]) -> str | None:
        name = source_of(metadata)
        if not name:
            return None
        return _HASH_PREFIX.sub("", Path(str(name)).name)

    def _info(self, document_id: str, records: list[tuple[str, dict]]) -> DocumentInfo:
        first = min(
            (md for _, md in records),
            key=lambda md: md.get("chunk_index") if isinstance(md.get("chunk_index"), int) else 10**9,
        )
        size = first.get("file_size")
        pages = first.get("total_pages")
        return DocumentInfo(
            document_id=document_id,
            filename=self._display_name(first),
            number_of_chunks=len(records),
            total_pages=pages if isinstance(pages, int) else None,
            file_size_bytes=size if isinstance(size, int) else None,
            uploaded_at=first.get("created"),
            content_hash=first.get("version_id"),
            format=first.get("format"),
            title=first.get("title"),
        )

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    def upload(
        self,
        stream: BinaryIO,
        filename: str | None,
        content_type: str | None,
    ) -> tuple[UploadResponse, bool]:
        """Validate, store, index and make a PDF searchable.

        Returns ``(response, created)``; ``created`` is False for a duplicate.
        Blocking by design: run it in a worker thread (a plain ``def`` route).
        """

        started = perf_counter()
        processor = self._require_processor()
        safe_name = self.sanitize_filename(filename)
        self._check_content_type(content_type)

        tmp_path, content_hash, _size = self._stream_to_temp(stream)
        try:
            self._validate_pdf(tmp_path)

            with self._index_lock:
                existing_id = self._find_by_content_hash(content_hash)
                if existing_id is not None:
                    return self._duplicate_response(
                        existing_id, safe_name, content_hash, started
                    ), False

                stored_name = f"{content_hash[:16]}_{safe_name}"
                document_id = hashlib.sha256(stored_name.encode("utf-8")).hexdigest()
                final_path = self.documents_dir / stored_name
                os.replace(tmp_path, final_path)

                try:
                    processor.document_processing_pipeline(
                        path=str(final_path),
                        vector_store=self.vector_store,
                    )
                except Exception as exc:
                    logger.exception("Indexing failed for an uploaded document.")
                    # Classify only after the pipeline itself failed, so a
                    # scanned PDF that the loader can OCR is never rejected.
                    no_text = not self._has_extractable_text(final_path)
                    self._rollback(content_hash, final_path)
                    if no_text:
                        raise InvalidRequestError(_NO_TEXT_MESSAGE) from exc
                    raise IndexingError(
                        f"Indexing failed ({type(exc).__name__}); see the server log."
                    ) from exc

                records = self._records_for(document_id)
                if not records:
                    self._rollback(content_hash, final_path)
                    raise InvalidRequestError(
                        "No chunks were indexed: the PDF has no extractable text, "
                        "or every chunk already exists in another document."
                    )

                info = self._info(document_id, records)
                warnings = self._chunk_warnings(records)
                indexes = self.rs.refresh_indexes()
                warnings += self._index_warnings(indexes)
        finally:
            tmp_path.unlink(missing_ok=True)

        return (
            UploadResponse(
                status="indexed",
                document_id=document_id,
                filename=info.filename or safe_name,
                number_of_chunks=info.number_of_chunks,
                indexing_duration=round(perf_counter() - started, 3),
                message="Document indexed and searchable.",
                content_hash=content_hash,
                retrieval_indexes=indexes,
                warnings=warnings,
            ),
            True,
        )

    def _duplicate_response(
        self,
        existing_id: str,
        uploaded_name: str,
        content_hash: str,
        started: float,
    ) -> UploadResponse:
        records = self._records_for(existing_id)
        info = self._info(existing_id, records) if records else None
        return UploadResponse(
            status="duplicate",
            document_id=existing_id,
            filename=(info.filename if info and info.filename else uploaded_name),
            number_of_chunks=info.number_of_chunks if info else 0,
            indexing_duration=round(perf_counter() - started, 3),
            message="An identical file is already indexed; nothing was added.",
            content_hash=content_hash,
            duplicate_of=info.filename if info else None,
        )

    @staticmethod
    def _chunk_warnings(records: list[tuple[str, dict]]) -> list[str]:
        expected = max(
            (md.get("total_chunks") for _, md in records if isinstance(md.get("total_chunks"), int)),
            default=None,
        )
        if expected is not None and len(records) < expected:
            return [
                f"{expected - len(records)} of {expected} chunks were not stored because "
                "identical chunks (same section and text) already exist from another "
                "document; the existing pipeline keys chunks by content."
            ]
        return []

    @staticmethod
    def _index_warnings(indexes: dict[str, IndexRefreshItem]) -> list[str]:
        return [
            f"The {name} index could not be refreshed ({item.error}); "
            "the document may not be searchable through it until it is."
            for name, item in indexes.items()
            if not item.ok
        ]

    def _rollback(self, content_hash: str, stored_file: Path) -> None:
        """Undo a failed/empty indexing run. Safe: no chunk with this content
        hash existed before this upload started (checked under the lock)."""

        try:
            data = self.chroma.get(where={"version_id": content_hash}, include=[])
            ids = data.get("ids") or []
            for start in range(0, len(ids), _DELETE_BATCH):
                self.chroma.delete(ids=ids[start : start + _DELETE_BATCH])
        except Exception:
            logger.exception("Rollback of partially indexed chunks failed.")
        stored_file.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Listing / details
    # ------------------------------------------------------------------

    def list_documents(self, limit: int, offset: int) -> DocumentListResponse:
        try:
            groups, unidentified = self._group_all()
        except Exception as exc:
            raise ServiceUnavailableError(f"Could not read ChromaDB: {exc}") from exc

        infos = [self._info(doc_id, records) for doc_id, records in groups.items()]
        infos.sort(key=lambda d: (d.uploaded_at or "", d.filename or ""), reverse=True)
        page = infos[offset : offset + limit]
        return DocumentListResponse(
            total_documents=len(infos),
            total_chunks=sum(d.number_of_chunks for d in infos) + unidentified,
            returned=len(page),
            offset=offset,
            limit=limit,
            documents=page,
        )

    def get_document(self, document_id: str) -> DocumentDetailResponse:
        records = self._records_for(document_id)
        if not records:
            raise NotFoundError(f"Document {document_id!r} not found.")
        info = self._info(document_id, records)

        expected = max(
            (md.get("total_chunks") for _, md in records if isinstance(md.get("total_chunks"), int)),
            default=None,
        )
        sample = self.chroma.get(
            ids=[rid for rid, _ in records[:3]], include=["documents", "metadatas"]
        )
        samples = [
            ChunkSummary(
                chunk_id=None if (md or {}).get("chunk_id") is None else str(md["chunk_id"]),
                file_id=document_id,
                source=info.filename,
                chunk_index=md.get("chunk_index") if isinstance((md or {}).get("chunk_index"), int) else None,
                preview=(text or "")[:200],
            )
            for text, md in zip(sample.get("documents") or [], sample.get("metadatas") or [])
        ]
        return DocumentDetailResponse(
            document=DocumentDetail(
                **info.model_dump(),
                expected_chunks=expected,
                chunks_by_type=dict(Counter(str(md.get("content_type", "unknown")) for _, md in records)),
                sample_chunks=samples,
            )
        )

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_document(self, document_id: str) -> DeleteResponse:
        """Remove one document's chunks (exact record ids) and its stored PDF,
        then refresh the retrieval indexes. Other documents are untouched."""

        with self._index_lock:
            records = self._records_for(document_id)
            if not records:
                raise NotFoundError(f"Document {document_id!r} not found.")
            info = self._info(document_id, records)

            ids = [rid for rid, _ in records]
            try:
                for start in range(0, len(ids), _DELETE_BATCH):
                    self.chroma.delete(ids=ids[start : start + _DELETE_BATCH])
            except Exception as exc:
                logger.exception("Deleting chunks failed.")
                raise IndexingError(f"Deleting the document failed ({type(exc).__name__}).") from exc

            if self._records_for(document_id):
                raise IndexingError("Some chunks of the document could not be deleted.")

            removed = self._remove_stored_files(md.get("file_name") for _, md in records)
            indexes = self.rs.refresh_indexes()

        return DeleteResponse(
            document_id=document_id,
            filename=info.filename,
            chunks_deleted=len(ids),
            stored_file_removed=removed,
            retrieval_indexes=indexes,
            warnings=self._index_warnings(indexes),
        )

    def _remove_stored_files(self, file_names: Iterable[Any]) -> bool:
        """Delete the saved PDF(s) - only ever inside the documents directory."""

        removed = False
        for name in {str(n) for n in file_names if n}:
            candidate = (self.documents_dir / Path(name).name).resolve()
            if candidate.parent == self.documents_dir and candidate.is_file():
                candidate.unlink()
                removed = True
        return removed

