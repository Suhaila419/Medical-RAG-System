"""POST /retrieve and POST /retrieve/debug."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_retrieval_service
from src.api.routes.errors import handle_errors
from src.api.schemas.retrieval import DebugResponse, RetrieveRequest, RetrieveResponse
from src.api.services.retrieval_service import RetrievalService

router = APIRouter(tags=["retrieval"])


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve documents for a query",
)
@handle_errors
def retrieve(
    request: RetrieveRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrieveResponse:
    """Runs the existing pipeline (first-stage retrieval -> dedup -> cross-encoder
    rerank -> threshold -> semantic dedup) and returns the final ranking with
    content, metadata, source info, real scores and per-stage timings."""

    return service.retrieve(request)


@router.post(
    "/retrieve/debug",
    response_model=DebugResponse,
    summary="Retrieve with every intermediate stage exposed",
)
@handle_errors
def retrieve_debug(
    request: RetrieveRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> DebugResponse:
    """Same pipeline run, but returns each stage separately: BM25, vector,
    SPLADE, RRF, deduplication, reranker input/output, threshold, semantic
    dedup and final. Scores are exactly what each stage produced (see
    ``score_info``); a score a stage does not produce is ``null``."""

    return service.debug(request)
