import logging
import threading
from time import perf_counter

from langchain_core.documents import Document
from src.retrieval.postprocessing.semantic_deduplicator import (
    SemanticDeduplicator,
)
from src.indexing.vector_store import VectorStore
from src.retrieval.config import (
    RetrievalConfig,
    RetrievalMode,
    _parse_methods,
)
from src.retrieval.debug import stage_snapshot
from src.retrieval.query.query import Query, QueryProcessor
from src.retrieval.reranker import Reranker, RerankerModel
from src.retrieval.retrievers.bm25_retriever import Bm25Retriever
from src.retrieval.retrievers.hybrid_retriever import HybridRetriever
from src.retrieval.retrievers.single_retriever import SingleMethodRetriever
from src.retrieval.retrievers.vector_retriever import VectorRetriever

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        config: RetrievalConfig | None = None,
        splade_encoder=None,
    ):
        """
        ``splade_encoder`` is optional dependency injection (a custom or fake
        ``SpladeEncoder``-compatible object); by default one is built lazily
        from ``config`` the first time SPLADE is needed.
        """

        self.config = config or RetrievalConfig.from_settings()
        self.vector_store = vector_store
        self.mode = RetrievalMode.parse(self.config.retrieval_mode)
        self._splade_encoder = splade_encoder
        self._components: dict[str, object] = {}
        self._candidate_retrievers: dict[object, object] = {}
        self._build_lock = threading.RLock()

        self.query_processor = QueryProcessor()
        self.semantic_deduplicator = SemanticDeduplicator(
            embeddings=vector_store.embedding_model,
            similarity_threshold=self.config.semantic_dedup_threshold,
            lexical_threshold=self.config.lexical_dedup_threshold,
        )

        # Fail fast: build what the configured mode needs now, so a bad model
        # name or an unreadable index surfaces at startup, not on first query.
        # Components of other modes are built lazily, only if they are used.
        self._get_candidate_retriever(self.mode)

    # ------------------------------------------------------------------
    # Component construction (lazy, one per retrieval method)
    # ------------------------------------------------------------------

    def _candidate_k(self, method: str) -> int:
        return {
            "vector": self.config.vector_candidate_k,
            "bm25": self.config.bm25_candidate_k,
            "splade": self.config.splade_candidate_k,
        }[method]

    def _build_component(self, method: str):
        if method == "vector":
            return VectorRetriever(
                vector_store=self.vector_store,
                k=self.config.vector_candidate_k,
            )
        if method == "bm25":
            return Bm25Retriever(
                vector_store=self.vector_store,
                k=self.config.bm25_candidate_k,
                min_score=self.config.bm25_min_score,
            )
        if method == "splade":
            # Imported here so bm25 / vector modes never need scipy or the
            # SPLADE model stack.
            from src.retrieval.retrievers.splade_retriever import (
                SpladeRetriever,
            )

            return SpladeRetriever.from_config(
                vector_store=self.vector_store,
                config=self.config,
                encoder=self._splade_encoder,
            )
        raise ValueError(f"Unknown retrieval method: {method!r}")

    def _get_component(self, method: str):
        with self._build_lock:
            if method not in self._components:
                self._components[method] = self._build_component(method)
            return self._components[method]

    def _get_candidate_retriever(
        self,
        mode: RetrievalMode,
        methods: tuple[str, ...] | None = None,
        strict: bool = False,
    ):
        mode = RetrievalMode.parse(mode)
        if methods is not None and mode is not RetrievalMode.HYBRID:
            raise ValueError("'methods' only applies to hybrid mode.")
        key = (mode, methods, strict) if (methods or strict) else mode
        with self._build_lock:
            if key in self._candidate_retrievers:
                return self._candidate_retrievers[key]

            if mode is RetrievalMode.HYBRID:
                candidate_retriever = self._build_hybrid_retriever(
                    methods=methods,
                    strict=strict,
                )
            else:
                method = mode.value
                candidate_retriever = SingleMethodRetriever(
                    name=method,
                    retriever=self._get_component(method),
                    top_k=self.config.reranker_input_k,
                    k=self._candidate_k(method),
                )

            self._candidate_retrievers[key] = candidate_retriever
            return candidate_retriever

    def _build_hybrid_retriever(
        self,
        methods: tuple[str, ...] | None = None,
        strict: bool = False,
    ) -> HybridRetriever:
        methods = (
            _parse_methods(methods)
            if methods is not None
            else self.config.hybrid_methods
        )
        fail_fast = strict or self.config.hybrid_fail_fast
        built: dict[str, object] = {}
        for method in methods:
            try:
                built[method] = self._get_component(method)
            except Exception:
                if fail_fast:
                    raise
                logger.warning(
                    "Hybrid retrieval: '%s' could not be initialised and "
                    "will be left out of fusion.",
                    method,
                    exc_info=True,
                )

        if not built:
            raise RuntimeError(
                "Hybrid retrieval could not initialise any of: "
                f"{list(methods)}."
            )

        return HybridRetriever(
            vector_retriever=built.get("vector"),
            bm25_retriever=built.get("bm25"),
            splade_retriever=built.get("splade"),
            top_k=self.config.reranker_input_k,
            rrf_k=self.config.rrf_k,
            vector_k=self.config.vector_candidate_k,
            bm25_k=self.config.bm25_candidate_k,
            splade_k=self.config.splade_candidate_k,
            parallel_retrieval=self.config.parallel_retrieval,
            weights=self.config.rrf_weights,
            fail_fast=fail_fast,
        )

    # Backward compatible attribute access (now lazy).
    @property
    def vector_retriever(self) -> VectorRetriever:
        return self._get_component("vector")

    @property
    def bm25_retriever(self) -> Bm25Retriever:
        return self._get_component("bm25")

    @property
    def splade_retriever(self):
        return self._get_component("splade")

    @property
    def hybrid_retriever(self) -> HybridRetriever:
        return self._get_candidate_retriever(RetrievalMode.HYBRID)

    def retrieve_candidates(
        self,
        query: Query,
        mode: RetrievalMode | str | None = None,
        methods: tuple[str, ...] | list[str] | None = None,
        strict: bool = False,
        debug: bool = False,
    ) -> tuple[list[Document], dict | None]:
        """Candidate generation only: no rerank, threshold or semantic dedup.

        This is the first half of ``retrieval_pipeline`` exposed on its own, so
        a retrieval method (or a hybrid of chosen ``methods``) can be measured
        without the cross-encoder. ``strict=True`` raises if any requested
        method cannot be built or fails, instead of fusing the survivors.
        """

        trace = self._empty_trace(query) if debug else None
        if not query.normalized_query:
            query = self.query_processor.normalize_query(query=query)
            if trace is not None:
                trace["normalized_query"] = query.normalized_query

        candidate_retriever = self._get_candidate_retriever(
            self.mode if mode is None else mode,
            methods=tuple(methods) if methods is not None else None,
            strict=strict,
        )
        docs = candidate_retriever.retrieve(query=query, trace=trace)
        return docs, trace

    def refresh_indexes(self) -> dict[str, dict]:
        """Make in-memory indexes reflect the current ChromaDB contents.

        Call after documents were added or deleted, so the change is searchable
        without restarting the process:

        * vector - nothing to do (queries read ChromaDB live);
        * BM25   - an immutable snapshot built at construction, so a fresh
                   ``Bm25Retriever`` is built and swapped in;
        * SPLADE - incremental ``refresh()`` (only new chunks are encoded).

        Only indexes that were already built are refreshed; the others are
        built from the current data when first used. One index failing does
        not stop the others: each outcome is reported under its own key.
        """

        report: dict[str, dict] = {}

        with self._build_lock:
            built = set(self._components)

        if "bm25" in built:
            try:
                fresh = self._build_component("bm25")  # slow part, no lock held
            except Exception as exc:
                logger.exception("BM25 refresh failed.")
                report["bm25"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            else:
                with self._build_lock:
                    self._components["bm25"] = fresh
                    # Hybrid / single wrappers hold the old BM25 object.
                    self._candidate_retrievers.clear()
                inner = fresh.bm25_retriever
                report["bm25"] = {
                    "ok": True,
                    "chunks": len(inner.docs) if inner is not None else 0,
                }

        if "splade" in built:
            try:
                stats = self._components["splade"].refresh()
            except Exception as exc:
                logger.exception("SPLADE refresh failed.")
                report["splade"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            else:
                report["splade"] = {"ok": True, "chunks": stats.get("total"), "detail": stats}

        return report

    def refresh_splade(self, force: bool = False) -> dict:
        """Sync the SPLADE index with ChromaDB (e.g. after new uploads)."""

        return self.splade_retriever.refresh(force=force)

    def threshold(self, documents: list[Document]) -> list[Document]:
        if self.config.relevance_threshold is None:
            return documents
        
        return [
            doc
            for doc in documents
            if doc.metadata.get("rerank_score", 0)
            > self.config.relevance_threshold
        ]

    @staticmethod
    def _empty_trace(query: Query) -> dict:
        return {
            "query": query.original_query,
            "normalized_query": query.normalized_query,
            "timings": {
                "semantic_deduplication_ms": 0.0,
                "query_normalization_ms": 0.0,
                "embedding_ms": None,
                "vector_search_ms": 0.0,
                "bm25_search_ms": 0.0,
                "splade_search_ms": 0.0,
                "rrf_ms": 0.0,
                "deduplication_ms": 0.0,
                "reranker_ms": 0.0,
                "threshold_ms": 0.0,
                "context_expansion_ms": 0.0,
                "serialization_ms": None,
                "total_ms": 0.0,
            },
            "stages": {
                "after_semantic_dedup": [],
                "vector": [],
                "bm25": [],
                "splade": [],
                "rrf": [],
                "after_dedup": [],
                "reranker_input": [],
                "after_rerank": [],
                "after_threshold": [],
                "final": [],
            },
            "candidate_funnel": {},
        }

    def _retrieve_single_query(
        self,
        query: Query,
        reranker: Reranker,
        debug: bool = False,
        mode: RetrievalMode | str | None = None,
    ) -> tuple[list[Document], dict | None]:
        total_start = perf_counter()
        trace = self._empty_trace(query) if debug else None

        normalization_start = perf_counter()
        if not query.normalized_query:
            query = self.query_processor.normalize_query(query=query)
        normalization_ms = (perf_counter() - normalization_start) * 1000
        if trace is not None:
            trace["query"] = query.original_query
            trace["normalized_query"] = query.normalized_query
            trace["timings"]["query_normalization_ms"] = normalization_ms

        candidate_retriever = self._get_candidate_retriever(
            self.mode if mode is None else mode
        )
        candidate_docs = candidate_retriever.retrieve(
            query=query,
            trace=trace,
        )

        rerank_start = perf_counter()
        reranked_docs = reranker.rerank(
            query=query,
            documents=candidate_docs,
        )
        reranker_ms = (perf_counter() - rerank_start) * 1000

        threshold_start = perf_counter()
        thresholded_docs = self.threshold(reranked_docs)
        threshold_ms = (perf_counter() - threshold_start) * 1000

        semantic_dedup_start = perf_counter()

        deduplicated_docs = self.semantic_deduplicator.deduplicate(
            thresholded_docs
        )

        semantic_dedup_ms = (
            perf_counter() - semantic_dedup_start
        ) * 1000

        final_docs = deduplicated_docs[: self.config.final_top_k]

        if trace is not None:
            trace["timings"].update(
                {
                    "reranker_ms": reranker_ms,
                    "threshold_ms": threshold_ms,
                    "semantic_deduplication_ms": semantic_dedup_ms,
                    "total_ms": (perf_counter() - total_start) * 1000,
                }
            )

            trace["stages"].update(
                {
                    "after_rerank": stage_snapshot(reranked_docs),
                    "after_threshold": stage_snapshot(thresholded_docs),
                    "after_semantic_dedup": stage_snapshot(deduplicated_docs),
                    "final": stage_snapshot(final_docs),
                }
            )

            trace["candidate_funnel"].update(
                {
                    "after_rerank": len(reranked_docs),
                    "after_threshold": len(thresholded_docs),
                    "after_semantic_dedup": len(deduplicated_docs),
                    "final": len(final_docs),
                }
            )

        return final_docs, trace

    def retrieval_pipeline(
        self,
        query: Query,
        reranker_model: RerankerModel,
        decomposition: bool ,
        mode: RetrievalMode | str | None = None,
    ) -> tuple[list[list[Document]], list[Query]]:
        reranker = Reranker(
            model=reranker_model,
            top_k=self.config.reranker_output_k,
            batch_size=self.config.reranker_batch_size,
        )

        if decomposition:
            queries = self.query_processor.decompose_query(query=query)
        else:
            queries = [query]

        documents_for_queries: list[list[Document]] = []
        for current_query in queries:
            documents, _ = self._retrieve_single_query(
                query=current_query,
                reranker=reranker,
                debug=False,
                mode=mode,
            )
            documents_for_queries.append(documents)

        return documents_for_queries, queries

    def retrieval_pipeline_debug(
        self,
        query: Query,
        reranker_model: RerankerModel,
        decomposition: bool = False,
        mode: RetrievalMode | str | None = None,
    ) -> tuple[list[list[Document]], list[Query], list[dict]]:
        reranker = Reranker(
            model=reranker_model,
            top_k=self.config.reranker_output_k,
            batch_size=self.config.reranker_batch_size,
        )

        if decomposition:
            queries = self.query_processor.decompose_query(query=query)
        else:
            queries = [query]

        documents_for_queries: list[list[Document]] = []
        traces: list[dict] = []

        for current_query in queries:
            documents, trace = self._retrieve_single_query(
                query=current_query,
                reranker=reranker,
                debug=True,
                mode=mode,
            )
            documents_for_queries.append(documents)
            traces.append(trace)

        return documents_for_queries, queries, traces
