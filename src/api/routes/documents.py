"""Document upload and management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Path, Query, Response, UploadFile, status

from src.api.dependencies import get_document_service
from src.api.routes.errors import handle_errors
from src.api.schemas.documents import (
    DeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    UploadResponse,
)
from src.api.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF",
    responses={
        200: {"description": "Identical file already indexed; nothing was added (`status: duplicate`)."},
        413: {"description": "File larger than API_MAX_UPLOAD_MB."},
        415: {"description": "Not a PDF (extension, content type or content)."},
        422: {"description": "Unreadable, encrypted, empty or text-less PDF."},
        503: {"description": "Indexing pipeline unavailable."},
    },
)
@handle_errors
def upload_document(
    response: Response,
    file: UploadFile = File(..., description="The PDF file (multipart/form-data)."),
    service: DocumentService = Depends(get_document_service),
) -> UploadResponse:
    """Stores the PDF, runs the project's existing indexing pipeline, and
    refreshes the BM25/SPLADE indexes so the document is searchable at once.

    Indexing is slow for big books (parsing + embedding); the request returns
    when it is finished. Re-uploading identical content returns
    `status: duplicate` with HTTP 200.
    """

    try:
        result, created = service.upload(
            stream=file.file,
            filename=file.filename,
            content_type=file.content_type,
        )
    finally:
        file.file.close()
    if not created:
        response.status_code = status.HTTP_200_OK
    return result


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
@handle_errors
def list_documents(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Every indexed document with its chunk count and metadata, newest first."""

    return service.list_documents(limit=limit, offset=offset)


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get one document",
    responses={404: {"description": "No such document."}},
)
@handle_errors
def get_document(
    document_id: str = Path(..., min_length=1, max_length=200),
    service: DocumentService = Depends(get_document_service),
) -> DocumentDetailResponse:
    """Document metadata, chunk statistics and a few sample chunks."""

    return service.get_document(document_id)


@router.delete(
    "/{document_id}",
    response_model=DeleteResponse,
    summary="Delete a document and its chunks",
    responses={404: {"description": "No such document."}},
)
@handle_errors
def delete_document(
    document_id: str = Path(..., min_length=1, max_length=200),
    service: DocumentService = Depends(get_document_service),
) -> DeleteResponse:
    """Deletes exactly this document's chunks from ChromaDB (by record id),
    removes its stored PDF, and refreshes the BM25/SPLADE indexes. Chunks of
    other documents are never touched."""

    return service.delete_document(document_id)
