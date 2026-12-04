"""Request/response models for the evaluation endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ConfigName = Literal[
    "bm25",
    "vector",
    "splade",
    "hybrid",
    "hybrid_rerank",
    "hybrid3",
    "hybrid3_rerank",
    "pipeline",
]
IdField = Literal["chunk_id", "file_id", "source"]


class EvalItem(BaseModel):
    query: str = Field(min_length=1, examples=["Example question"])
    relevant_doc_ids: list[str] = Field(min_length=1, examples=[["doc_1", "doc_2"]])

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank.")
        return value

    @field_validator("relevant_doc_ids")
    @classmethod
    def _clean_ids(cls, value: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(v for v in value if v and v.strip()))
        if not cleaned:
            raise ValueError("relevant_doc_ids must contain at least one non-empty id.")
        return cleaned


class EvaluateRequest(BaseModel):
    dataset: list[EvalItem] = Field(min_length=1, max_length=1000)
    configuration: ConfigName = Field(
        default="hybrid_rerank",
        description="Which retrieval configuration to evaluate. "
        "List them with GET /evaluate/configurations.",
    )
    k: int = Field(default=5, ge=1, le=100, description="Cutoff K for the @K metrics.")
    id_field: IdField = Field(
        default="chunk_id",
        description="Which stored metadata field `relevant_doc_ids` refer to. "
        "Use `file_id` or `source` to evaluate at document (not chunk) level.",
    )


class CompareRequest(BaseModel):
    dataset: list[EvalItem] = Field(min_length=1, max_length=1000)
    configurations: list[ConfigName] = Field(
        default=["bm25", "vector", "hybrid", "hybrid_rerank"],
        min_length=1,
        max_length=8,
    )
    k: int = Field(default=5, ge=1, le=100)
    id_field: IdField = "chunk_id"

    @field_validator("configurations")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class Metrics(BaseModel):
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    mrr: float = Field(description="Reciprocal rank of the first relevant hit within top K.")
    average_precision: float = Field(
        description="AP@K for one query; its mean over queries is MAP."
    )
    ndcg_at_k: float
    hit_rate_at_k: float


class QueryEvaluation(BaseModel):
    query: str
    relevant_doc_ids: list[str]
    retrieved_ids: list[str | None] = Field(
        description="Top-K ids in rank order (null = chunk without that id field)."
    )
    hits: list[str]
    first_relevant_rank: int | None
    metrics: Metrics
    latency_ms: float
    unknown_relevant_ids: list[str] = Field(
        default_factory=list,
        description="Relevant ids that do not exist in the collection "
        "(likely a typo in the dataset).",
    )


class ConfigurationInfo(BaseModel):
    name: str
    description: str
    components: list[str]
    reranked: bool
    max_k: int | None = Field(description="Largest K this configuration can fill.")
    available: bool
    unavailable_reason: str | None = None


class ConfigurationEvaluation(BaseModel):
    configuration: str
    description: str
    status: Literal["success", "failed", "unavailable"]
    error: str | None = None
    k: int
    id_field: str
    num_queries: int
    duration_seconds: float
    average_latency_ms: float | None = None
    average_metrics: Metrics | None = Field(
        default=None, description="Macro average over queries (MAP = mean of AP)."
    )
    per_query: list[QueryEvaluation] = Field(default_factory=list)


class EvaluateResponse(BaseModel):
    status: Literal["success"] = "success"
    evaluation: ConfigurationEvaluation
    warnings: list[str] = Field(default_factory=list)
    metric_definitions: dict[str, str]


class CompareResponse(BaseModel):
    status: Literal["success", "partial"] = "success"
    k: int
    id_field: str
    num_queries: int
    duration_seconds: float
    evaluations: list[ConfigurationEvaluation]
    summary: dict[str, Metrics] = Field(
        description="configuration -> average metrics (successful ones only)."
    )
    best_by_metric: dict[str, str] = Field(
        description="metric -> configuration with the highest average."
    )
    warnings: list[str] = Field(default_factory=list)
    metric_definitions: dict[str, str]


class ConfigurationsResponse(BaseModel):
    status: Literal["success"] = "success"
    configurations: list[ConfigurationInfo]


class ChunkSummary(BaseModel):
    chunk_id: str | None
    file_id: str | None
    source: str | None
    chunk_index: int | None
    preview: str


class ChunksResponse(BaseModel):
    status: Literal["success"] = "success"
    total_chunks: int
    returned: int
    offset: int
    limit: int
    chunks: list[ChunkSummary]
