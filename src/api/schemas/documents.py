"""Request/response models for the document management endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.api.schemas.evaluation import ChunkSummary


class IndexRefreshItem(BaseModel):
    """Outcome of refreshing one in-memory retrieval index."""

    ok: bool
    chunks: int | None = Field(default=None, description="Chunks the index now holds.")
    detail: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class UploadResponse(BaseModel):
    status: Literal["indexed", "duplicate"] = Field(
        description="`indexed`: new document. `duplicate`: identical content "
        "is already indexed; nothing was added."
    )
    document_id: str = Field(
        description="Identifier of the document (the `file_id` stored on every "
        "chunk). Use it with GET/DELETE /documents/{document_id}, and as "
        "`relevant_doc_ids` with `id_field=file_id` in /evaluate."
    )
    filename: str
    number_of_chunks: int
    indexing_duration: float = Field(description="Seconds spent on this request's indexing work.")
    message: str
    content_hash: str = Field(description="SHA-256 of the file bytes (`version_id`).")
    duplicate_of: str | None = Field(
        default=None,
        description="For `duplicate`: filename the existing document was uploaded as.",
    )
    retrieval_indexes: dict[str, IndexRefreshItem] = Field(
        default_factory=dict,
        description="Refresh result of the BM25 / SPLADE indexes (vector search needs none).",
    )
    warnings: list[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    document_id: str
    filename: str | None = None
    number_of_chunks: int
    total_pages: int | None = None
    file_size_bytes: int | None = None
    uploaded_at: str | None = Field(
        default=None, description="ISO timestamp recorded by the loader when the file was stored."
    )
    content_hash: str | None = None
    format: str | None = None
    title: str | None = None


class DocumentDetail(DocumentInfo):
    expected_chunks: int | None = Field(
        default=None,
        description="Chunks the pipeline produced for this file (`total_chunks` metadata). "
        "Lower `number_of_chunks` means some were skipped as already present.",
    )
    chunks_by_type: dict[str, int] = Field(default_factory=dict)
    sample_chunks: list[ChunkSummary] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    status: Literal["success"] = "success"
    total_documents: int
    total_chunks: int
    returned: int
    offset: int
    limit: int
    documents: list[DocumentInfo]


class DocumentDetailResponse(BaseModel):
    status: Literal["success"] = "success"
    document: DocumentDetail


class DeleteResponse(BaseModel):
    status: Literal["deleted"] = "deleted"
    document_id: str
    filename: str | None
    chunks_deleted: int
    stored_file_removed: bool
    retrieval_indexes: dict[str, IndexRefreshItem] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
