"""Information-retrieval metrics (binary relevance), computed at a cutoff K.

Pure functions with no dependency on the retrieval stack, so they can be unit
tested against hand-computed values.

Conventions (all computed on the top-K of the ranked list):

* The ranked list is de-duplicated by id (first occurrence wins). An entry of
  ``None`` stands for a retrieved item that has no usable id: it occupies a
  rank but can never be relevant.
* ``precision@K``  = relevant retrieved in top K / **K** (so a short list is
  penalised, as in the usual definition).
* ``recall@K``     = relevant retrieved in top K / |relevant|.
* ``F1@K``         = harmonic mean of the two (0 when both are 0).
* ``MRR``          = 1 / rank of the first relevant item within the top K,
  else 0 (i.e. reciprocal rank with cutoff K).
* ``AP@K``         = sum over relevant hits at rank i of precision@i, divided
  by min(|relevant|, K). The mean over queries is MAP.
* ``NDCG@K``       = DCG / IDCG with binary gain and a log2(rank + 1)
  discount; IDCG assumes min(|relevant|, K) relevant items ranked first.
* ``hit_rate@K``   = 1 if any relevant item is in the top K, else 0.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

METRIC_NAMES = (
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "mrr",
    "average_precision",
    "ndcg_at_k",
    "hit_rate_at_k",
)


def dedupe_ranked(ids: Sequence[str | None]) -> list[str | None]:
    """Drop repeated ids (keep first); ``None`` entries are always kept."""

    seen: set[str] = set()
    out: list[str | None] = []
    for item in ids:
        if item is None:
            out.append(None)
        elif item not in seen:
            seen.add(item)
            out.append(item)
    return out


def compute_query_metrics(
    ranked_ids: Sequence[str | None],
    relevant_ids: Collection[str],
    k: int,
) -> dict[str, float]:
    """All metrics for one query. ``relevant_ids`` must be non-empty."""

    if k < 1:
        raise ValueError("k must be >= 1.")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must not be empty.")

    top = dedupe_ranked(ranked_ids)[:k]
    is_hit = [item is not None and item in relevant for item in top]
    hits = sum(is_hit)

    precision = hits / k
    recall = hits / len(relevant)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    first = next((i for i, hit in enumerate(is_hit, start=1) if hit), None)
    mrr = 1.0 / first if first else 0.0

    running_hits = 0
    precision_sum = 0.0
    for rank, hit in enumerate(is_hit, start=1):
        if hit:
            running_hits += 1
            precision_sum += running_hits / rank
    average_precision = precision_sum / min(len(relevant), k)

    dcg = sum(1.0 / math.log2(rank + 1) for rank, hit in enumerate(is_hit, 1) if hit)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    ndcg = dcg / ideal if ideal > 0 else 0.0

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "mrr": mrr,
        "average_precision": average_precision,
        "ndcg_at_k": ndcg,
        "hit_rate_at_k": 1.0 if hits else 0.0,
    }


def average_metrics(per_query: Sequence[dict[str, float]]) -> dict[str, float]:
    """Macro-average each metric over queries (MAP = mean of AP)."""

    if not per_query:
        return {name: 0.0 for name in METRIC_NAMES}
    return {
        name: sum(m[name] for m in per_query) / len(per_query)
        for name in METRIC_NAMES
    }
