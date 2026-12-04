"""Request/response models for /retrieve and /retrieve/debug."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.api.schemas.common import (
    SCORE_DESCRIPTIONS,
    DocumentOut,
    QueryInfo,
    StageTimings,
)

Mode = Literal["bm25", "vector", "splade", "hybrid"]


class RetrieveRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        examples=["What is the main topic of this document?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description=(
            "How many final documents to return. Capped at the configured "
            "final_top_k (see /health); the cap that was applied is returned "
            "in `top_k_applied`."
        ),
        examples=[5],
    )
    decomposition: bool = Field(
        default=False,
        description="Split the query into sub-queries with the existing LLM "
        "decomposition chain (needs the Groq key; adds an LLM call).",
    )
    mode: Mode | None = Field(
        default=None,
        description="First-stage retrieval mode. Default: the configured RETRIEVAL_MODE.",
    )

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank.")
        return value


class QueryResults(BaseModel):
    """Final documents for one (sub-)query."""

    query: QueryInfo
    total_results: int
    results: list[DocumentOut]


class RetrieveResponse(BaseModel):
    status: Literal["success"] = "success"
    query: str = Field(description="The original query.")
    normalized_query: str
    rewritten_query: str | None = Field(
        default=None,
        description="Always null: the project has no query-rewriting step. "
        "`normalized_query` is deterministic text normalisation only.",
    )
    decomposed_queries: list[QueryInfo] | None = Field(
        default=None, description="null unless decomposition was requested."
    )
    mode: str
    top_k_requested: int | None
    top_k_applied: int
    results: list[DocumentOut] = Field(
        description=(
            "Final ranking. With decomposition this is the per-sub-query lists "
            "concatenated in sub-query order with duplicates removed (no "
            "re-ranking); see `query_results` for the separate lists."
        )
    )
    query_results: list[QueryResults]
    total_results: int
    timings: StageTimings
    score_info: dict[str, str] = Field(default=SCORE_DESCRIPTIONS)
    notes: list[str] = Field(default_factory=list)


class StageOut(BaseModel):
    name: str
    description: str
    ran: bool = Field(description="False if this stage does not exist in the active mode.")
    score_fields: list[str] = Field(
        description="Which score fields this stage can populate (see score_info)."
    )
    count: int
    documents: list[DocumentOut]


class DebugRun(BaseModel):
    """Full trace for one (sub-)query."""

    query: QueryInfo
    mode: str
    active_methods: list[str]
    branch_errors: dict[str, str] | None = None
    stages: list[StageOut]
    candidate_funnel: dict[str, int]
    timings: StageTimings


class DebugResponse(BaseModel):
    status: Literal["success"] = "success"
    query: str
    normalized_query: str
    rewritten_query: str | None = None
    decomposed_queries: list[QueryInfo] | None = None
    mode: str
    top_k_requested: int | None
    top_k_applied: int
    runs: list[DebugRun]
    final_results: list[DocumentOut]
    total_results: int
    timings: StageTimings
    score_info: dict[str, str] = Field(default=SCORE_DESCRIPTIONS)
    notes: list[str] = Field(default_factory=list)


class ComponentStatus(BaseModel):
    ok: bool
    detail: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    initialized: bool
    retrieval_mode: str | None = None
    limits: dict[str, int] = Field(default_factory=dict)
    components: dict[str, ComponentStatus] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
