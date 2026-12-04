from collections.abc import Iterable


_STAGE_ORDER = (
    "vector",
    "bm25",
    "splade",
    "rrf",
    "after_dedup",
    "reranker_input",
    "after_rerank",
    "after_threshold",
    "final",
)


def _stage_has_gold(stage: list[dict], gold_chunk_ids: set[str]) -> bool:
    return any(
        str(candidate.get("chunk_id")) in gold_chunk_ids
        for candidate in stage
        if candidate.get("chunk_id") is not None
    )


def classify_gold_trace(
    trace: dict,
    gold_chunk_ids: Iterable[str],
) -> dict:
    """Locate where a gold chunk disappears in a debug retrieval trace."""

    gold_ids = {str(chunk_id) for chunk_id in gold_chunk_ids}
    presence = {
        stage: _stage_has_gold(trace["stages"].get(stage, []), gold_ids)
        for stage in _STAGE_ORDER
    }

    # Traces written before SPLADE existed carry neither key: they ran the
    # original vector + bm25 pair, and always fused.
    active = trace.get("active_methods") or ["vector", "bm25"]
    is_fused = trace.get("retrieval_mode", "hybrid") == "hybrid"

    if not any(presence[method] for method in active):
        failure = "candidate_retrieval_failure"
    elif is_fused and not presence["rrf"]:
        failure = "fusion_failure"
    elif not presence["after_dedup"]:
        failure = "deduplication_failure"
    elif not presence["reranker_input"]:
        failure = "pre_reranker_truncation"
    elif not presence["after_rerank"]:
        failure = "reranking_failure"
    elif not presence["after_threshold"]:
        failure = "threshold_failure"
    elif not presence["final"]:
        failure = "final_top_k_failure"
    else:
        failure = None

    def _method_failed(method: str) -> bool | None:
        # None = this method did not run, so it cannot have failed.
        return (not presence[method]) if method in active else None

    return {
        "gold_present": presence,
        "semantic_retrieval_failure": _method_failed("vector"),
        "lexical_retrieval_failure": _method_failed("bm25"),
        "sparse_expansion_retrieval_failure": _method_failed("splade"),
        "failure_category": failure,
    }
