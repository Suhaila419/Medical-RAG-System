import logging
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

from langchain_core.documents import Document

from src.indexing.loaders.settings import settings
from src.retrieval.debug import stage_snapshot
from src.retrieval.query.query import Query
from src.retrieval.retrievers.document_id import get_document_id
from src.retrieval.retrievers.rrf_fusion import RRFFusion

logger = logging.getLogger(__name__)

# Fusion order. It is also the tie-break order for equal RRF scores, which
# keeps the legacy vector-then-bm25 behaviour when splade is absent.
METHOD_ORDER = ("vector", "bm25", "splade")


class HybridRetrievalError(RuntimeError):
    """Raised when every hybrid branch failed."""


@dataclass
class BranchResult:
    name: str
    docs: list[Document] = field(default_factory=list)
    elapsed_ms: float = 0.0
    error: str | None = None


class HybridRetriever:
    """Runs several retrieval branches and merges them with weighted RRF.

    Branches are optional: pass any of ``vector_retriever``,
    ``bm25_retriever`` and ``splade_retriever``. With the first two only, this
    behaves exactly as the original two-way hybrid.
    """

    def __init__(
        self,
        vector_retriever=None,
        bm25_retriever=None,
        top_k: int = settings.TOP_K,
        rrf_k: int = settings.RRF_K,
        vector_k: int | None = None,
        bm25_k: int | None = None,
        parallel_retrieval: bool = False,
        splade_retriever=None,
        splade_k: int | None = None,
        weights: Mapping[str, float] | None = None,
        fail_fast: bool = False,
    ):
        retrievers = {
            "vector": (vector_retriever, vector_k),
            "bm25": (bm25_retriever, bm25_k),
            "splade": (splade_retriever, splade_k),
        }

        weights = dict(weights or {})
        unknown = set(weights) - set(METHOD_ORDER)
        if unknown:
            raise ValueError(
                f"Unknown RRF weight keys {sorted(unknown)}; "
                f"expected a subset of {list(METHOD_ORDER)}."
            )
        if any(weight < 0 for weight in weights.values()):
            raise ValueError("RRF weights must be >= 0.")
        self.weights = {
            name: float(weights.get(name, 1.0)) for name in METHOD_ORDER
        }

        # Only configured branches with a positive weight take part.
        self.branches: dict[str, tuple[object, int | None]] = {
            name: (retriever, k)
            for name, (retriever, k) in retrievers.items()
            if retriever is not None and self.weights[name] > 0
        }
        if not self.branches:
            raise ValueError(
                "HybridRetriever needs at least one retrieval branch with a "
                "weight above 0."
            )
        if len(self.branches) == 1:
            logger.warning(
                "HybridRetriever is running with a single branch (%s); "
                "fusion will not change the ranking.",
                next(iter(self.branches)),
            )

        # Kept for backward compatibility with code that reads them directly.
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.splade_retriever = splade_retriever
        self.top_k = top_k
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.splade_k = splade_k
        self.parallel_retrieval = parallel_retrieval
        self.fail_fast = fail_fast
        self.rrf = RRFFusion(rrf_k=rrf_k)

    @property
    def active_methods(self) -> list[str]:
        return [name for name in METHOD_ORDER if name in self.branches]

    def _run_branch(self, name: str, query: str) -> BranchResult:
        retriever, k = self.branches[name]
        start = perf_counter()
        try:
            docs = retriever.retrieve(query, k)
            error = None
        except Exception as exc:
            if self.fail_fast:
                raise
            logger.warning(
                "Hybrid branch '%s' failed and will be skipped: %s",
                name,
                exc,
                exc_info=True,
            )
            docs, error = [], f"{type(exc).__name__}: {exc}"
        return BranchResult(
            name=name,
            docs=docs,
            elapsed_ms=(perf_counter() - start) * 1000,
            error=error,
        )

    def _retrieve_branches(self, query: str) -> dict[str, BranchResult]:
        names = self.active_methods

        if not self.parallel_retrieval or len(names) == 1:
            return {name: self._run_branch(name, query) for name in names}

        # Opt-in only: the vector client implementation is outside this folder,
        # so thread safety must be verified in the deployment before enabling.
        with ThreadPoolExecutor(max_workers=len(names)) as executor:
            futures = {
                name: executor.submit(self._run_branch, name, query)
                for name in names
            }
            return {name: future.result() for name, future in futures.items()}

    def retrieve(
        self,
        query: Query,
        trace: dict | None = None,
    ) -> list[Document]:
        normalized_query = query.normalized_query
        results = self._retrieve_branches(normalized_query)

        errors = {
            name: result.error
            for name, result in results.items()
            if result.error is not None
        }
        if len(errors) == len(results):
            raise HybridRetrievalError(
                f"All hybrid retrieval branches failed: {errors}"
            )

        rrf_start = perf_counter()
        fused_docs = self.rrf.fuse(
            ranked_lists=[results[name].docs for name in results],
            weights=[self.weights[name] for name in results],
        )
        rrf_ms = (perf_counter() - rrf_start) * 1000

        dedup_start = perf_counter()
        unique_docs = self._deduplicate(fused_docs)
        dedup_ms = (perf_counter() - dedup_start) * 1000

        candidates = unique_docs[: self.top_k]

        if trace is not None:
            trace["retrieval_mode"] = "hybrid"
            trace["active_methods"] = list(results)
            if errors:
                trace["branch_errors"] = errors

            trace["timings"].update(
                {
                    f"{name}_search_ms": result.elapsed_ms
                    for name, result in results.items()
                }
            )
            trace["timings"].update(
                {
                    "rrf_ms": rrf_ms,
                    "deduplication_ms": dedup_ms,
                }
            )

            trace["stages"].update(
                {
                    name: stage_snapshot(result.docs)
                    for name, result in results.items()
                }
            )
            trace["stages"].update(
                {
                    "rrf": stage_snapshot(fused_docs),
                    "after_dedup": stage_snapshot(unique_docs),
                    "reranker_input": stage_snapshot(candidates),
                }
            )

            trace["candidate_funnel"].update(
                {name: len(result.docs) for name, result in results.items()}
            )
            trace["candidate_funnel"].update(
                {
                    "after_union_rrf": len(fused_docs),
                    "after_dedup": len(unique_docs),
                    "reranker_input": len(candidates),
                }
            )

        return candidates

    def _deduplicate(self, documents: list[Document]) -> list[Document]:
        seen = set()
        unique_documents = []

        for doc in documents:
            doc_id = get_document_id(doc)
            if doc_id in seen:
                continue
            seen.add(doc_id)
            unique_documents.append(doc)

        return unique_documents
