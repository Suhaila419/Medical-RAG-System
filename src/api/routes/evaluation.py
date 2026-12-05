"""Evaluation endpoints and corpus browsing."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_evaluation_service, get_retrieval_service
from src.api.routes.errors import handle_errors
from src.api.schemas.evaluation import (
    ChunksResponse,
    CompareRequest,
    CompareResponse,
    ConfigurationsResponse,
    EvaluateRequest,
    EvaluateResponse,
)
from src.api.services.evaluation_service import EvaluationService
from src.api.services.retrieval_service import RetrievalService

router = APIRouter(tags=["evaluation"])


@router.get(
    "/evaluate/configurations",
    response_model=ConfigurationsResponse,
    summary="List evaluable retrieval configurations",
)
@handle_errors
def list_configurations(
    service: EvaluationService = Depends(get_evaluation_service),
) -> ConfigurationsResponse:
    """Each configuration, its components, whether it is currently available,
    and `max_k` (the largest K it can fill)."""

    return service.list_configurations()


@router.post(
    "/evaluate",
    response_model=EvaluateResponse,
    summary="Evaluate one configuration on a dataset",
)
@handle_errors
def evaluate(
    request: EvaluateRequest,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluateResponse:
    """Computes Precision@K, Recall@K, F1@K, MRR, MAP (mean of AP@K), NDCG@K and
    Hit Rate@K per query and averaged. Relevance is binary; ids are matched on
    `id_field`. Queries are used as written (no LLM decomposition)."""

    return service.evaluate(request)


@router.post(
    "/evaluate/compare",
    response_model=CompareResponse,
    summary="Compare several configurations on the same dataset",
)
@handle_errors
def compare(
    request: CompareRequest,
    service: EvaluationService = Depends(get_evaluation_service),
) -> CompareResponse:
    """Runs each configuration on the same dataset with the same K and returns
    metrics per configuration plus the best configuration per metric. An
    unavailable/failed configuration is reported without hiding the others
    (`status: partial`)."""

    return service.compare(request)


@router.get(
    "/corpus/chunks",
    response_model=ChunksResponse,
    tags=["corpus"],
    summary="Browse stored chunks (to find ids for an evaluation dataset)",
)
@handle_errors
def list_chunks(
    source: str | None = Query(default=None, description="Only chunks whose `source` metadata equals this."),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    document_id: str | None = Query(default=None, description="Only chunks of this document (the `document_id` from /documents)."),
    service: RetrievalService = Depends(get_retrieval_service),
) -> ChunksResponse:
    """Lists `chunk_id`, `file_id`, `source` and a text preview straight from
    ChromaDB. Use the `chunk_id` values in `relevant_doc_ids`."""

    return service.list_chunks(
        source=source, limit=limit, offset=offset, document_id=document_id
    )
