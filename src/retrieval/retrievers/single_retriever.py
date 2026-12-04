from time import perf_counter

from langchain_core.documents import Document

from src.retrieval.debug import stage_snapshot
from src.retrieval.query.query import Query
from src.retrieval.retrievers.document_id import get_document_id


class SingleMethodRetriever:
    """Runs exactly one retrieval method (``bm25``, ``vector`` or ``splade``).

    It exposes the same ``retrieve(query, trace)`` interface as
    ``HybridRetriever`` so the rest of the pipeline (rerank, threshold,
    semantic dedup) does not care which mode is active. There is no fallback
    here: if the chosen method fails, the error propagates, because silently
    answering from a different method would hide a misconfiguration.
    """

    def __init__(
        self,
        name: str,
        retriever,
        top_k: int,
        k: int | None = None,
    ):
        self.name = name
        self.retriever = retriever
        self.top_k = top_k
        self.k = k

    def retrieve(
        self,
        query: Query,
        trace: dict | None = None,
    ) -> list[Document]:
        start = perf_counter()
        docs = self.retriever.retrieve(query.normalized_query, self.k)
        search_ms = (perf_counter() - start) * 1000

        dedup_start = perf_counter()
        seen = set()
        unique_docs = []
        for doc in docs:
            doc_id = get_document_id(doc)
            if doc_id in seen:
                continue
            seen.add(doc_id)
            unique_docs.append(doc)
        dedup_ms = (perf_counter() - dedup_start) * 1000

        candidates = unique_docs[: self.top_k]

        if trace is not None:
            trace["retrieval_mode"] = self.name
            trace["active_methods"] = [self.name]
            trace["timings"].update(
                {
                    f"{self.name}_search_ms": search_ms,
                    "deduplication_ms": dedup_ms,
                }
            )
            # No fusion happens in a single-method mode, so the "rrf" stage
            # stays empty.
            trace["stages"].update(
                {
                    self.name: stage_snapshot(docs),
                    "after_dedup": stage_snapshot(unique_docs),
                    "reranker_input": stage_snapshot(candidates),
                }
            )
            trace["candidate_funnel"].update(
                {
                    self.name: len(docs),
                    "after_dedup": len(unique_docs),
                    "reranker_input": len(candidates),
                }
            )

        return candidates
