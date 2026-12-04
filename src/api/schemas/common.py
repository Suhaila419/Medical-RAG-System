"""Schemas shared by the retrieval and evaluation endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

SCORE_DESCRIPTIONS: dict[str, str] = {
    "bm25_score": (
        "Raw BM25Okapi score (rank_bm25). Unbounded, >= 0, only comparable "
        "between documents for the same query."
    ),
    "similarity_score": (
        "ChromaDB relevance score from similarity_search_with_relevance_scores "
        "on a cosine space (1 - cosine distance). Higher is more similar."
    ),
    "splade_score": (
        "SPLADE sparse dot product between query and chunk term weights. "
        "Unbounded, >= 0."
    ),
    "rrf_score": (
        "Reciprocal Rank Fusion: sum over retrieval lists of "
        "weight / (rrf_k + rank). Only meaningful for ordering; the absolute "
        "value is tiny by construction."
    ),
    "rerank_score": (
        "Raw cross-encoder output (identity activation, not a probability). "
        "Unbounded; compare only within one query."
    ),
}


class Scores(BaseModel):
    """Scores a stage actually produced. Anything else is ``null``."""

    bm25_score: float | None = None
    similarity_score: float | None = None
    splade_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class Provenance(BaseModel):
    """Which first-stage retrievers returned this chunk, and at what rank."""

    from_vector: bool | None = None
    from_bm25: bool | None = None
    from_splade: bool | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    splade_rank: int | None = None


class SourceInfo(BaseModel):
    """Where a chunk came from, as far as its stored metadata says."""

    source: str | None = None
    file_id: str | None = None
    page: Any | None = None
    section: str | None = None
    chunk_index: int | None = None


class DocumentOut(BaseModel):
    """One retrieved chunk."""

    rank: int = Field(description="1-based position in this list/stage.")
    doc_id: str | None = Field(
        default=None,
        description="Pipeline identity (get_document_id), e.g. 'chunk:<sha>'.",
    )
    chunk_id: str | None = Field(
        default=None,
        description="Raw chunk_id metadata. Use this in evaluation datasets.",
    )
    file_id: str | None = None
    content: str | None = None
    content_available: bool = Field(
        default=True,
        description="False if the text could not be looked up for this stage entry.",
    )
    source_info: SourceInfo = Field(default_factory=SourceInfo)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Stored ChromaDB metadata (pipeline-added fields excluded).",
    )
    scores: Scores = Field(default_factory=Scores)
    provenance: Provenance = Field(default_factory=Provenance)


class QueryInfo(BaseModel):
    original_query: str
    normalized_query: str


class StageTimings(BaseModel):
    """Milliseconds per stage (``time.perf_counter``). ``null`` = did not run
    or is not measured by the existing pipeline."""

    query_rewriting_ms: float | None = Field(
        default=None,
        description="Always null: the project has no query-rewriting step.",
    )
    query_normalization_ms: float | None = None
    query_decomposition_ms: float | None = None
    bm25_search_ms: float | None = None
    vector_search_ms: float | None = Field(
        default=None,
        description="Includes embedding the query (done inside Chroma search).",
    )
    splade_search_ms: float | None = None
    rrf_fusion_ms: float | None = None
    deduplication_ms: float | None = None
    reranking_ms: float | None = None
    threshold_ms: float | None = None
    semantic_deduplication_ms: float | None = None
    pipeline_total_ms: float | None = Field(
        default=None,
        description="Sum of the pipeline's own total_ms over all sub-queries.",
    )
    total_ms: float = Field(
        description=(
            "Wall clock for the whole retrieval (decomposition + all "
            "sub-queries), excluding response building."
        )
    )
    slowest_stage: str | None = Field(
        default=None,
        description="Name of the slowest measured stage.",
    )
