"""Retrieval evaluation over the existing components.

Each named configuration is executed with the project's own classes:

* single methods / hybrids  -> ``Retriever.retrieve_candidates`` (the first half
  of the production pipeline, run with ``strict=True`` so a missing component
  fails loudly instead of silently changing what is being measured)
* ``*_rerank``              -> the above followed by the existing ``Reranker``
* ``pipeline``              -> the complete ``Retriever.retrieval_pipeline``
  (rerank + threshold + semantic dedup), exactly as production runs it
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter

from langchain_core.documents import Document

from src.api.schemas.evaluation import (
    CompareRequest,
    CompareResponse,
    ConfigurationEvaluation,
    ConfigurationInfo,
    ConfigurationsResponse,
    EvalItem,
    EvaluateRequest,
    EvaluateResponse,
    Metrics,
    QueryEvaluation,
)
from src.api.services.errors import (
    InvalidRequestError,
    ServiceError,
    ServiceUnavailableError,
)
from src.api.services.metrics import (
    METRIC_NAMES,
    average_metrics,
    compute_query_metrics,
    dedupe_ranked,
)
from src.api.services.retrieval_service import RetrievalService
from src.api.services.serialization import metadata_id
from src.retrieval.query.query import Query
from src.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)

METRIC_DEFINITIONS: dict[str, str] = {
    "precision_at_k": "relevant in top K / K.",
    "recall_at_k": "relevant in top K / number of relevant ids.",
    "f1_at_k": "harmonic mean of precision@K and recall@K.",
    "mrr": "1 / rank of the first relevant hit within the top K (0 if none).",
    "average_precision": "mean of precision@i over relevant hits, divided by min(#relevant, K); its mean over queries is MAP.",
    "ndcg_at_k": "binary-gain DCG with log2(rank+1) discount / ideal DCG for min(#relevant, K).",
    "hit_rate_at_k": "1 if any relevant id is in the top K, else 0.",
}


@dataclass(frozen=True)
class _Config:
    name: str
    description: str
    kind: str                       # "single" | "hybrid" | "pipeline"
    methods: tuple[str, ...]        # retrieval methods involved
    rerank: bool = False


_CONFIGS: dict[str, _Config] = {
    c.name: c
    for c in (
        _Config("bm25", "BM25 keyword search only (no reranker).", "single", ("bm25",)),
        _Config("vector", "ChromaDB vector search only (no reranker).", "single", ("vector",)),
        _Config("splade", "SPLADE sparse search only (no reranker).", "single", ("splade",)),
        _Config("hybrid", "Hybrid: BM25 + vector fused with RRF (no reranker).", "hybrid", ("vector", "bm25")),
        _Config("hybrid_rerank", "Hybrid BM25 + vector (RRF) followed by the cross-encoder reranker.", "hybrid", ("vector", "bm25"), True),
        _Config("hybrid3", "Three-way hybrid: vector + BM25 + SPLADE fused with RRF (no reranker).", "hybrid", ("vector", "bm25", "splade")),
        _Config("hybrid3_rerank", "Three-way hybrid followed by the cross-encoder reranker.", "hybrid", ("vector", "bm25", "splade"), True),
        _Config("pipeline", "The full production pipeline in the configured mode: rerank + threshold + semantic dedup.", "pipeline", ()),
    )
}


class EvaluationService:
    def __init__(self, retrieval_service: RetrievalService):
        self.rs = retrieval_service

    # ------------------------------------------------------------------
    # Configuration registry
    # ------------------------------------------------------------------

    def _methods_of(self, config: _Config) -> tuple[str, ...]:
        if config.kind == "pipeline":
            mode = self.rs.retriever.mode.value
            return self.rs.retriever.config.hybrid_methods if mode == "hybrid" else (mode,)
        return config.methods

    def max_k(self, config: _Config) -> int:
        """Largest K this configuration can actually fill."""

        c = self.rs.retriever.config
        pools = {
            "vector": c.vector_candidate_k,
            "bm25": c.bm25_candidate_k,
            "splade": c.splade_candidate_k,
        }
        methods = self._methods_of(config)
        pool = sum(pools[m] for m in methods)
        pool = min(pool, c.reranker_input_k)
        if config.rerank or config.kind == "pipeline":
            pool = min(pool, c.reranker_output_k)
        if config.kind == "pipeline":
            pool = min(pool, c.final_top_k)
        return pool

    def _availability(self, config: _Config) -> tuple[bool, str | None]:
        for method in self._methods_of(config):
            ok, reason = self.rs.component_ok(method)
            if not ok:
                return False, f"'{method}' is unavailable: {reason}"
        if (config.rerank or config.kind == "pipeline") and self.rs.reranker_model is None:
            return False, "the reranker model is not loaded"
        return True, None

    def list_configurations(self) -> ConfigurationsResponse:
        infos = []
        for config in _CONFIGS.values():
            available, reason = self._availability(config)
            infos.append(
                ConfigurationInfo(
                    name=config.name,
                    description=config.description,
                    components=list(self._methods_of(config))
                    + (["reranker"] if config.rerank or config.kind == "pipeline" else []),
                    reranked=config.rerank or config.kind == "pipeline",
                    max_k=self.max_k(config),
                    available=available,
                    unavailable_reason=reason,
                )
            )
        return ConfigurationsResponse(configurations=infos)

    # ------------------------------------------------------------------
    # Executing one query under one configuration
    # ------------------------------------------------------------------

    def _rank(self, config: _Config, text: str) -> list[Document]:
        retriever = self.rs.retriever
        query = Query(original_query=text)

        with self.rs.lock:
            if config.kind == "pipeline":
                doc_lists, _ = retriever.retrieval_pipeline(
                    query=query,
                    reranker_model=self.rs.reranker_model,
                    decomposition=False,
                )
                return doc_lists[0]

            if config.kind == "single":
                docs, trace = retriever.retrieve_candidates(
                    query, mode=config.methods[0], strict=True, debug=True
                )
            else:
                docs, trace = retriever.retrieve_candidates(
                    query,
                    mode="hybrid",
                    methods=config.methods,
                    strict=True,
                    debug=True,
                )

            # Guard: what ran must be what the configuration name promises
            # (e.g. an RRF weight of 0 would silently drop a branch).
            ran = set(trace.get("active_methods") or [])
            if ran != set(config.methods):
                raise InvalidRequestError(
                    f"Configuration '{config.name}' expects {sorted(config.methods)} "
                    f"but the pipeline ran {sorted(ran)}. Check RRF_WEIGHT_* "
                    "settings (a weight of 0 disables a branch)."
                )

            if config.rerank:
                reranker = Reranker(
                    model=self.rs.reranker_model,
                    top_k=retriever.config.reranker_output_k,
                    batch_size=retriever.config.reranker_batch_size,
                )
                docs = reranker.rerank(query=query, documents=docs)
            return docs

    @staticmethod
    def _id_of(doc: Document, id_field: str) -> str | None:
        return metadata_id(doc.metadata or {}, id_field)

    def _known_ids(self, id_field: str) -> set[str]:
        data = self.rs.chroma.get(include=["metadatas"])
        return {
            value
            for value in (
                metadata_id(m or {}, id_field) for m in (data.get("metadatas") or [])
            )
            if value is not None
        }

    def _evaluate_config(
        self,
        config: _Config,
        dataset: list[EvalItem],
        k: int,
        id_field: str,
        known_ids: set[str],
    ) -> ConfigurationEvaluation:
        start = perf_counter()
        base = dict(
            configuration=config.name,
            description=config.description,
            k=k,
            id_field=id_field,
            num_queries=len(dataset),
        )

        available, reason = self._availability(config)
        if not available:
            return ConfigurationEvaluation(
                status="unavailable",
                error=reason,
                duration_seconds=perf_counter() - start,
                **base,
            )

        per_query: list[QueryEvaluation] = []
        raw_metrics: list[dict[str, float]] = []
        latencies: list[float] = []

        for item in dataset:
            q_start = perf_counter()
            try:
                docs = self._rank(config, item.query)
            except Exception as exc:
                logger.warning("Evaluation of '%s' failed.", config.name, exc_info=True)
                return ConfigurationEvaluation(
                    status="failed",
                    error=(
                        f"Query {item.query!r} failed: "
                        f"{type(exc).__name__}: {exc}. No partial metrics are "
                        "reported."
                    ),
                    duration_seconds=perf_counter() - start,
                    **base,
                )
            latency_ms = (perf_counter() - q_start) * 1000

            ranked = dedupe_ranked([self._id_of(d, id_field) for d in docs])[:k]
            metrics = compute_query_metrics(ranked, item.relevant_doc_ids, k)
            relevant = set(item.relevant_doc_ids)
            hits = [r for r in ranked if r is not None and r in relevant]
            first = next(
                (i for i, r in enumerate(ranked, 1) if r is not None and r in relevant),
                None,
            )
            raw_metrics.append(metrics)
            latencies.append(latency_ms)
            per_query.append(
                QueryEvaluation(
                    query=item.query,
                    relevant_doc_ids=item.relevant_doc_ids,
                    retrieved_ids=ranked,
                    hits=hits,
                    first_relevant_rank=first,
                    metrics=Metrics(**metrics),
                    latency_ms=latency_ms,
                    unknown_relevant_ids=[
                        r for r in item.relevant_doc_ids if r not in known_ids
                    ],
                )
            )

        return ConfigurationEvaluation(
            status="success",
            duration_seconds=perf_counter() - start,
            average_latency_ms=sum(latencies) / len(latencies),
            average_metrics=Metrics(**average_metrics(raw_metrics)),
            per_query=per_query,
            **base,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _validate(self, names: list[str], k: int) -> list[_Config]:
        configs = [_CONFIGS[name] for name in names]
        too_small = {
            c.name: self.max_k(c) for c in configs if k > self.max_k(c)
        }
        if too_small:
            raise InvalidRequestError(
                f"k={k} is larger than what these configurations can return "
                f"(their max_k): {too_small}. Lower k, or raise the "
                "corresponding *_candidate_k / reranker_* settings."
            )
        return configs

    def _dataset_warnings(
        self, dataset: list[EvalItem], known_ids: set[str], id_field: str
    ) -> list[str]:
        warnings: list[str] = []
        unknown = sorted(
            {r for item in dataset for r in item.relevant_doc_ids if r not in known_ids}
        )
        if unknown:
            shown = ", ".join(unknown[:5]) + (" ..." if len(unknown) > 5 else "")
            warnings.append(
                f"{len(unknown)} relevant id(s) do not exist as '{id_field}' in the "
                f"collection ({shown}). They can never be retrieved; check the "
                "dataset (GET /corpus/chunks lists valid ids)."
            )
        return warnings

    def evaluate(self, request: EvaluateRequest) -> EvaluateResponse:
        (config,) = self._validate([request.configuration], request.k)
        known = self._known_ids(request.id_field)
        evaluation = self._evaluate_config(
            config, request.dataset, request.k, request.id_field, known
        )
        if evaluation.status == "unavailable":
            raise ServiceUnavailableError(evaluation.error or "configuration unavailable")
        if evaluation.status == "failed":
            raise ServiceError(evaluation.error or "evaluation failed")
        return EvaluateResponse(
            evaluation=evaluation,
            warnings=self._dataset_warnings(request.dataset, known, request.id_field),
            metric_definitions=METRIC_DEFINITIONS,
        )

    def compare(self, request: CompareRequest) -> CompareResponse:
        start = perf_counter()
        configs = self._validate(request.configurations, request.k)
        known = self._known_ids(request.id_field)

        evaluations = [
            self._evaluate_config(c, request.dataset, request.k, request.id_field, known)
            for c in configs
        ]

        ok = [e for e in evaluations if e.status == "success"]
        summary = {e.configuration: e.average_metrics for e in ok}
        best: dict[str, str] = {}
        for metric in METRIC_NAMES:
            if ok:
                best[metric] = max(
                    ok, key=lambda e: getattr(e.average_metrics, metric)
                ).configuration

        warnings = self._dataset_warnings(request.dataset, known, request.id_field)
        for e in evaluations:
            if e.status != "success":
                warnings.append(f"{e.configuration}: {e.status} - {e.error}")

        return CompareResponse(
            status="success" if len(ok) == len(evaluations) else "partial",
            k=request.k,
            id_field=request.id_field,
            num_queries=len(request.dataset),
            duration_seconds=perf_counter() - start,
            evaluations=evaluations,
            summary=summary,
            best_by_metric=best,
            warnings=warnings,
            metric_definitions=METRIC_DEFINITIONS,
        )
