"""Root and health endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.dependencies import get_retrieval_service
from src.api.routes.errors import handle_errors
from src.api.schemas.retrieval import HealthResponse
from src.api.services.retrieval_service import RetrievalService

router = APIRouter(tags=["system"])

ENDPOINTS = [
    {"method": "GET", "path": "/", "purpose": "This page."},
    {"method": "GET", "path": "/health", "purpose": "Component status, limits and warnings."},
    {"method": "POST", "path": "/retrieve", "purpose": "Run the retrieval pipeline; final ranked documents + timings."},
    {"method": "POST", "path": "/retrieve/debug", "purpose": "Same, plus every intermediate stage (BM25, vector, SPLADE, RRF, reranker...)."},
    {"method": "GET", "path": "/evaluate/configurations", "purpose": "Retrieval configurations that can be evaluated."},
    {"method": "POST", "path": "/evaluate", "purpose": "Evaluate one configuration on a dataset."},
    {"method": "POST", "path": "/evaluate/compare", "purpose": "Evaluate and compare several configurations."},
    {"method": "GET", "path": "/corpus/chunks", "purpose": "Browse chunk ids to build an evaluation dataset."},
]


@router.get("/", summary="API information")
def root() -> dict[str, Any]:
    """Name, version, docs link and the available endpoints."""

    return {
        "name": "RAG Retriever Testing API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ENDPOINTS,
    }


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health of the API and retrieval components",
)
def health(request: Request) -> HealthResponse:
    """200 when initialised (status may be ``degraded`` with warnings);
    503 if startup failed or a critical component is down."""

    service: RetrievalService | None = getattr(
        request.app.state, "retrieval_service", None
    )
    if service is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "initialized": False,
                "error": getattr(request.app.state, "init_error", "not initialised"),
            },
        )
    report = service.health()
    if report.status == "unhealthy":
        raise HTTPException(status_code=503, detail=report.model_dump())
    return report
