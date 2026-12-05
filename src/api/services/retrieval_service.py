"""Service layer over the *existing* retrieval pipeline.

Nothing here implements retrieval. It calls ``Retriever.retrieval_pipeline_debug``
(the same pipeline the application uses), reshapes its output into API
schemas, and measures what the pipeline does not time itself (decomposition).
"""

from __future__ import annotations

import logging
import threading
from time import perf_counter
from typing import Any

from langchain_core.documents import Document

from src.api.schemas.common import DocumentOut, QueryInfo, StageTimings
from src.api.schemas.documents import IndexRefreshItem
from src.api.schemas.evaluation import ChunkSummary, ChunksResponse
from src.api.schemas.retrieval import (
    ComponentStatus,
    DebugResponse,
    DebugRun,
    HealthResponse,
    QueryResults,
    RetrieveRequest,
    RetrieveResponse,
    StageOut,
)
from src.api.services.errors import (
    InvalidRequestError,
    ServiceUnavailableError,
    UpstreamError,
)
from src.api.services.serialization import (
    ContentResolver,
    document_to_out,
    source_of,
)
from src.retrieval.query.query import Query
from src.retrieval.retrievers.document_id import get_document_id

logger = logging.getLogger(__name__)

REWRITING_NOTE = (
    "The project has no query-rewriting step, so rewritten_query is null. "
    "normalized_query is deterministic text normalisation (QueryProcessor)."
)

# (trace key, description, score fields the stage can carry)
_STAGES: tuple[tuple[str, str, list[str]], ...] = (
    ("vector", "ChromaDB vector search (cosine), before fusion.", ["similarity_score"]),
    ("bm25", "BM25 keyword search over all stored chunks, before fusion.", ["bm25_score"]),
    ("splade", "SPLADE learned-sparse search, before fusion.", ["splade_score"]),
    ("rrf", "Reciprocal Rank Fusion of the retrieval lists (hybrid mode only).", ["rrf_score"]),
    ("after_dedup", "Candidate list after removing duplicate chunk ids.", ["rrf_score"]),
    ("reranker_input", "Candidates handed to the cross-encoder (cut to reranker_input_k).", ["rrf_score"]),
    ("after_rerank", "Cross-encoder ordering, best reranker_output_k.", ["rerank_score"]),
    ("after_threshold", "After the relevance threshold on rerank_score (if configured).", ["rerank_score"]),
    ("after_semantic_dedup", "After semantic/lexical near-duplicate removal.", ["rerank_score"]),
    ("final", "Final documents returned by the pipeline (cut to top_k).", ["rerank_score"]),
)

# timings key in the pipeline trace -> field of StageTimings
_SLOWEST_CANDIDATES = (
    "query_decomposition",
    "query_normalization",
    "bm25_search",
    "vector_search",
    "splade_search",
    "rrf_fusion",
    "deduplication",
    "reranking",
    "threshold",
    "semantic_deduplication",
)


def _slowest(timings: dict[str, float | None]) -> str | None:
    measured = {
        name: timings[f"{name}_ms"]
        for name in _SLOWEST_CANDIDATES
        if timings.get(f"{name}_ms") is not None
    }
    return max(measured, key=measured.get) if measured else None


def _stage_timings(
    traces: list[dict],
    total_ms: float,
    decomposition_ms: float | None = None,
) -> StageTimings:
    """Aggregate pipeline traces (summing sub-queries) into StageTimings.

    A stage that did not run in the active mode is ``null``, not ``0.0``,
    because the pipeline's trace pre-fills 0.0 for everything.
    """

    def total(key: str, runs: list[dict]) -> float | None:
        values = [t["timings"].get(key) for t in runs]
        values = [v for v in values if v is not None]
        return float(sum(values)) if values else None

    def ran(method: str, trace: dict) -> bool:
        return method in (trace.get("active_methods") or [])

    values: dict[str, float | None] = {
        "query_decomposition_ms": decomposition_ms,
        "query_normalization_ms": total("query_normalization_ms", traces),
        "bm25_search_ms": total("bm25_search_ms", [t for t in traces if ran("bm25", t)]),
        "vector_search_ms": total("vector_search_ms", [t for t in traces if ran("vector", t)]),
        "splade_search_ms": total("splade_search_ms", [t for t in traces if ran("splade", t)]),
        "rrf_fusion_ms": total(
            "rrf_ms", [t for t in traces if t.get("retrieval_mode") == "hybrid"]
        ),
        "deduplication_ms": total("deduplication_ms", traces),
        "reranking_ms": total("reranker_ms", traces),
        "threshold_ms": total("threshold_ms", traces),
        "semantic_deduplication_ms": total("semantic_deduplication_ms", traces),
        "pipeline_total_ms": total("total_ms", traces),
    }
    return StageTimings(
        **values,
        total_ms=total_ms,
        slowest_stage=_slowest(values),
    )


class _RunResult:
    """Everything one request produced, before it is shaped for the client."""

    def __init__(self):
        self.mode: str = ""
        self.queries: list[Query] = []
        self.decomposed: bool = False
        self.doc_lists: list[list[Document]] = []
        self.traces: list[dict] = []
        self.timings: StageTimings | None = None
        self.top_k_applied: int = 0
        self.notes: list[str] = []


class RetrievalService:
    """Holds the long-lived components and runs the existing pipeline."""

    def __init__(self, retriever, reranker_model, vector_store):
        self.retriever = retriever
        self.reranker_model = reranker_model
        self.vector_store = vector_store
        self.chroma = vector_store.get_vector_store()
        # Models are not documented as thread-safe; requests are served from a
        # threadpool, so pipeline execution is serialised.
        self.lock = threading.RLock()
        self._status: dict[str, ComponentStatus] = {}

    # ------------------------------------------------------------------
    # Component lifecycle
    # ------------------------------------------------------------------

    def ensure_component(self, name: str) -> Any:
        """Build (once) and return a retriever component, recording the result."""

        try:
            component = getattr(self.retriever, f"{name}_retriever")
        except Exception as exc:
            self._status[name] = ComponentStatus(
                ok=False, error=f"{type(exc).__name__}: {exc}"
            )
            raise ServiceUnavailableError(
                f"The '{name}' retriever could not be initialised: {exc}"
            ) from exc
        if name not in self._status or not self._status[name].ok:
            self._status[name] = ComponentStatus(ok=True)
        return component

    def warmup(self) -> None:
        """Initialise the heavy components now, so no request pays for it."""

        config = self.retriever.config
        needed = {"vector", "bm25"}
        if self.retriever.mode.value == "splade" or "splade" in config.hybrid_methods:
            needed.add("splade")
        for name in sorted(needed):
            try:
                self.ensure_component(name)
            except ServiceUnavailableError:
                logger.warning("Component '%s' failed to initialise.", name, exc_info=True)

    def component_ok(self, name: str) -> tuple[bool, str | None]:
        """(available, reason). Not yet built counts as available (lazy)."""

        status = self._status.get(name)
        if status is not None and not status.ok:
            return False, status.error
        return True, None

    # ------------------------------------------------------------------
    # Keeping retrieval indexes in step with ChromaDB
    # ------------------------------------------------------------------

    def refresh_indexes(self) -> dict[str, IndexRefreshItem]:
        """Make new / deleted chunks visible to BM25 and SPLADE (no restart).

        Never raises: a failure is reported per index so the caller (an
        upload that already succeeded) can surface it as a warning.
        """

        try:
            report = self.retriever.refresh_indexes()
        except Exception as exc:
            logger.exception("Index refresh failed.")
            return {
                "retrieval": IndexRefreshItem(
                    ok=False, error=f"{type(exc).__name__}: {exc}"
                )
            }
        return {name: IndexRefreshItem(**item) for name, item in report.items()}

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def _chroma_count(self) -> int:
        try:
            return int(self.chroma._collection.count())
        except Exception:
            return len(self.chroma.get(include=[]).get("ids") or [])

    def limits(self) -> dict[str, int]:
        c = self.retriever.config
        return {
            "final_top_k": c.final_top_k,
            "reranker_output_k": c.reranker_output_k,
            "reranker_input_k": c.reranker_input_k,
            "vector_candidate_k": c.vector_candidate_k,
            "bm25_candidate_k": c.bm25_candidate_k,
            "splade_candidate_k": c.splade_candidate_k,
        }

    def health(self) -> HealthResponse:
        components: dict[str, ComponentStatus] = {}
        warnings: list[str] = []
        info: list[str] = []
        chroma_count: int | None = None

        try:
            chroma_count = self._chroma_count()
            components["vector_store"] = ComponentStatus(
                ok=True, detail={"chunks": chroma_count}
            )
            if chroma_count == 0:
                # Normal before the first upload: informational, not degraded.
                info.append("The ChromaDB collection is empty; queries return no results until a document is uploaded (POST /documents/upload).")
        except Exception as exc:
            components["vector_store"] = ComponentStatus(
                ok=False, error=f"{type(exc).__name__}: {exc}"
            )

        for name in ("vector", "bm25", "splade"):
            status = self._status.get(name)
            if status is None:
                continue
            components[name] = status.model_copy(deep=True)

        bm25 = self._status.get("bm25")
        if bm25 is not None and bm25.ok and chroma_count is not None:
            try:
                inner = self.retriever.bm25_retriever.bm25_retriever
                indexed = len(inner.docs) if inner is not None else 0
                components["bm25"].detail["indexed_chunks"] = indexed
                if indexed != chroma_count:
                    warnings.append(
                        f"BM25 indexed {indexed} chunks but ChromaDB holds "
                        f"{chroma_count}; the BM25 index is built at startup, "
                        "restart the API after indexing."
                    )
            except Exception:
                pass

        splade = self._status.get("splade")
        if splade is not None and splade.ok and chroma_count is not None:
            index = getattr(self.retriever.splade_retriever, "index", None)
            if index is not None:
                components["splade"].detail["indexed_chunks"] = len(index)
                if len(index) != chroma_count:
                    warnings.append(
                        f"SPLADE index has {len(index)} chunks but ChromaDB "
                        f"holds {chroma_count}; call Retriever.refresh_splade()."
                    )

        components["reranker"] = ComponentStatus(
            ok=self.reranker_model is not None,
            detail={"load_ms": getattr(self.reranker_model, "load_ms", None)},
        )

        failed = [n for n, s in components.items() if not s.ok]
        critical = {"vector_store", "vector", "reranker"} & set(failed)
        if critical:
            status = "unhealthy"
        elif failed or warnings:
            status = "degraded"
        else:
            status = "healthy"

        return HealthResponse(
            status=status,
            initialized=True,
            retrieval_mode=self.retriever.mode.value,
            limits=self.limits(),
            components=components,
            warnings=info + warnings,
        )

    # ------------------------------------------------------------------
    # Running the pipeline
    # ------------------------------------------------------------------

    def _run(self, request: RetrieveRequest) -> _RunResult:
        result = _RunResult()
        config = self.retriever.config
        mode = request.mode
        result.mode = mode or self.retriever.mode.value

        needs_splade = result.mode == "splade" or (
            result.mode == "hybrid" and "splade" in config.hybrid_methods
        )
        if result.mode == "splade":
            self.ensure_component("splade")
        elif result.mode in ("bm25", "vector"):
            self.ensure_component(result.mode)
        elif needs_splade:
            # Hybrid tolerates a missing SPLADE (the Retriever drops it and
            # logs); the trace's active_methods reveals what really ran.
            try:
                self.ensure_component("splade")
            except ServiceUnavailableError:
                result.notes.append(
                    "SPLADE is configured for hybrid but unavailable; "
                    "fusion ran without it (see active_methods)."
                )

        limit = config.final_top_k
        result.top_k_applied = min(request.top_k or limit, limit)
        if request.top_k and request.top_k > limit:
            result.notes.append(
                f"top_k={request.top_k} exceeds the configured final_top_k={limit}; "
                f"returning at most {limit}."
            )

        total_start = perf_counter()
        original = Query(original_query=request.query)

        decomposition_ms: float | None = None
        if request.decomposition:
            start = perf_counter()
            try:
                result.queries = self.retriever.query_processor.decompose_query(
                    query=original
                )
            except Exception as exc:
                raise UpstreamError(
                    f"Query decomposition failed: {type(exc).__name__}: {exc}"
                ) from exc
            decomposition_ms = (perf_counter() - start) * 1000
            result.decomposed = True
            if not result.queries:
                raise UpstreamError("Query decomposition returned no sub-queries.")
        else:
            result.queries = [original]

        for sub_query in result.queries:
            with self.lock:
                doc_lists, _, traces = self.retriever.retrieval_pipeline_debug(
                    query=sub_query,
                    reranker_model=self.reranker_model,
                    decomposition=False,
                    mode=mode,
                )
            result.doc_lists.extend(doc_lists)
            result.traces.extend(traces)

        result.doc_lists = [docs[: result.top_k_applied] for docs in result.doc_lists]
        total_ms = (perf_counter() - total_start) * 1000
        result.timings = _stage_timings(result.traces, total_ms, decomposition_ms)
        return result

    @staticmethod
    def _query_info(query: Query) -> QueryInfo:
        return QueryInfo(
            original_query=query.original_query,
            normalized_query=query.normalized_query,
        )

    @staticmethod
    def _merge_results(doc_lists: list[list[Document]]) -> list[DocumentOut]:
        """Concatenate per-sub-query lists, drop duplicates, renumber ranks."""

        seen: set[str] = set()
        merged: list[DocumentOut] = []
        for docs in doc_lists:
            for doc in docs:
                doc_id = get_document_id(doc)
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                merged.append(document_to_out(doc, rank=len(merged) + 1))
        return merged

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        run = self._run(request)
        query_results = [
            QueryResults(
                query=self._query_info(query),
                total_results=len(docs),
                results=[document_to_out(d, r) for r, d in enumerate(docs, 1)],
            )
            for query, docs in zip(run.queries, run.doc_lists)
        ]
        results = (
            query_results[0].results
            if len(query_results) == 1
            else self._merge_results(run.doc_lists)
        )
        notes = [REWRITING_NOTE, *run.notes]
        if not results:
            notes.append("No documents were returned for this query.")

        return RetrieveResponse(
            query=request.query,
            normalized_query=run.queries[0].normalized_query
            if not run.decomposed
            else self.retriever.query_processor.normalize_text(request.query),
            decomposed_queries=(
                [self._query_info(q) for q in run.queries] if run.decomposed else None
            ),
            mode=run.mode,
            top_k_requested=request.top_k,
            top_k_applied=run.top_k_applied,
            results=results,
            query_results=query_results,
            total_results=len(results),
            timings=run.timings,
            notes=notes,
        )

    def debug(self, request: RetrieveRequest) -> DebugResponse:
        run = self._run(request)

        resolver = ContentResolver(self.chroma)
        for docs in run.doc_lists:
            resolver.prime(docs)
        resolver.resolve(
            entry
            for trace in run.traces
            for stage in trace["stages"].values()
            for entry in stage
        )

        runs: list[DebugRun] = []
        for query, docs, trace in zip(run.queries, run.doc_lists, run.traces):
            runs.append(self._debug_run(query, docs, trace, run, resolver))

        results = (
            [document_to_out(d, r) for r, d in enumerate(run.doc_lists[0], 1)]
            if len(run.doc_lists) == 1
            else self._merge_results(run.doc_lists)
        )
        notes = [REWRITING_NOTE, *run.notes]
        return DebugResponse(
            query=request.query,
            normalized_query=run.queries[0].normalized_query
            if not run.decomposed
            else self.retriever.query_processor.normalize_text(request.query),
            decomposed_queries=(
                [self._query_info(q) for q in run.queries] if run.decomposed else None
            ),
            mode=run.mode,
            top_k_requested=request.top_k,
            top_k_applied=run.top_k_applied,
            runs=runs,
            final_results=results,
            total_results=len(results),
            timings=run.timings,
            notes=notes,
        )

    def _debug_run(
        self,
        query: Query,
        final_docs: list[Document],
        trace: dict,
        run: _RunResult,
        resolver: ContentResolver,
    ) -> DebugRun:
        active = list(trace.get("active_methods") or [])
        mode = trace.get("retrieval_mode") or run.mode

        stages: list[StageOut] = []
        for name, description, score_fields in _STAGES:
            entries = trace["stages"].get(name, [])
            if name in ("vector", "bm25", "splade"):
                ran = name in active
            elif name == "rrf":
                ran = mode == "hybrid"
            else:
                ran = True

            if name == "final":
                documents = [document_to_out(d, r) for r, d in enumerate(final_docs, 1)]
            else:
                documents = [resolver.snapshot_to_out(e) for e in entries]
            stages.append(
                StageOut(
                    name=name,
                    description=description,
                    ran=ran,
                    score_fields=score_fields,
                    count=len(documents),
                    documents=documents,
                )
            )

        return DebugRun(
            query=self._query_info(query),
            mode=mode,
            active_methods=active,
            branch_errors=trace.get("branch_errors"),
            stages=stages,
            candidate_funnel=dict(trace.get("candidate_funnel") or {}),
            timings=_stage_timings([trace], trace["timings"].get("total_ms") or 0.0),
        )

    # ------------------------------------------------------------------
    # Corpus browsing (to build evaluation datasets)
    # ------------------------------------------------------------------

    def list_chunks(
        self,
        source: str | None,
        limit: int,
        offset: int,
        preview_chars: int = 200,
        document_id: str | None = None,
    ) -> ChunksResponse:
        # Loader-written chunks use `file_name`; other writers use `source`.
        conditions: list[dict] = []
        if source:
            conditions.append({"$or": [{"source": source}, {"file_name": source}]})
        if document_id:
            conditions.append({"file_id": document_id})
        where = (
            None
            if not conditions
            else conditions[0] if len(conditions) == 1 else {"$and": conditions}
        )
        try:
            data = self.chroma.get(
                where=where,
                limit=limit,
                offset=offset,
                include=["documents", "metadatas"],
            )
            total = (
                len(self.chroma.get(where=where, include=[]).get("ids") or [])
                if where
                else self._chroma_count()
            )
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Could not read chunks from ChromaDB: {exc}"
            ) from exc

        chunks = []
        for text, metadata in zip(data.get("documents") or [], data.get("metadatas") or []):
            metadata = metadata or {}
            index = metadata.get("chunk_index")
            chunks.append(
                ChunkSummary(
                    chunk_id=None if metadata.get("chunk_id") is None else str(metadata["chunk_id"]),
                    file_id=None if metadata.get("file_id") is None else str(metadata["file_id"]),
                    source=None if source_of(metadata) is None else str(source_of(metadata)),
                    chunk_index=index if isinstance(index, int) else None,
                    preview=(text or "")[:preview_chars],
                )
            )
        return ChunksResponse(
            total_chunks=total,
            returned=len(chunks),
            offset=offset,
            limit=limit,
            chunks=chunks,
        )
