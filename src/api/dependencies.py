"""FastAPI dependencies: access to the services created at startup."""

from __future__ import annotations

from fastapi import HTTPException, Request

from src.api.services.document_service import DocumentService
from src.api.services.evaluation_service import EvaluationService
from src.api.services.retrieval_service import RetrievalService


def get_retrieval_service(request: Request) -> RetrievalService:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        error = getattr(request.app.state, "init_error", "not initialised")
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval components are not available: {error}",
        )
    return service


def get_evaluation_service(request: Request) -> EvaluationService:
    service = getattr(request.app.state, "evaluation_service", None)
    if service is None:
        error = getattr(request.app.state, "init_error", "not initialised")
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval components are not available: {error}",
        )
    return service


def get_document_service(request: Request) -> DocumentService:
    service = getattr(request.app.state, "document_service", None)
    if service is None:
        error = getattr(request.app.state, "documents_error", None) or getattr(
            request.app.state, "init_error", "not initialised"
        )
        raise HTTPException(
            status_code=503,
            detail=f"Document service is not available: {error}",
        )
    return service
