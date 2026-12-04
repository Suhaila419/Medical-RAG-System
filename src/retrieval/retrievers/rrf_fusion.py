from collections import defaultdict
from collections.abc import Sequence

from langchain_core.documents import Document

from src.indexing.loaders.settings import settings
from src.retrieval.retrievers.document_id import get_document_id


class RRFFusion:
    def __init__(self, rrf_k: int = settings.RRF_K):
        if rrf_k < 0:
            raise ValueError(f"rrf_k must be >= 0, got {rrf_k}.")
        self.rrf_k = rrf_k

    def fuse(
        self,
        ranked_lists: list[list[Document]],
        top_k: int | None = None,
        weights: Sequence[float] | None = None,
    ) -> list[Document]:
        """Reciprocal Rank Fusion.

        ``weights`` (optional) holds one non-negative multiplier per ranked
        list, in the same order. Each list contributes
        ``weight / (rrf_k + rank)`` per document; omitting ``weights`` is the
        classic unweighted RRF (all weights 1.0). A weight of 0 disables a
        list entirely.
        """

        if weights is None:
            weights = [1.0] * len(ranked_lists)
        elif len(weights) != len(ranked_lists):
            raise ValueError(
                f"Got {len(weights)} weights for {len(ranked_lists)} lists."
            )
        if any(weight < 0 for weight in weights):
            raise ValueError("RRF weights must be >= 0.")

        scores = defaultdict(float)
        documents: dict[str, Document] = {}

        for docs, weight in zip(ranked_lists, weights):
            if weight == 0:
                continue

            seen_in_list = set()

            for rank, doc in enumerate(docs, start=1):
                doc_id = get_document_id(doc)

                # A retriever should contribute at most once per candidate.
                # Otherwise duplicate rows inside one branch get extra RRF votes.
                if doc_id in seen_in_list:
                    continue
                seen_in_list.add(doc_id)

                scores[doc_id] += weight / (self.rrf_k + rank)
                if doc_id not in documents:
                    documents[doc_id] = Document(
                        page_content=doc.page_content,
                        metadata=dict(doc.metadata),
                    )
                else:
                    self._merge_metadata(documents[doc_id], doc)

        # Preserve the legacy stable tie behavior. Tie-breaking itself should
        # be evaluated separately rather than changed without benchmark data.
        ranked_doc_ids = sorted(
            scores,
            key=scores.get,
            reverse=True,
        )

        results = []
        for doc_id in ranked_doc_ids:
            doc = documents[doc_id]
            doc.metadata["rrf_score"] = float(scores[doc_id])
            results.append(doc)

        if top_k is not None:
            return results[:top_k]
        return results

    @staticmethod
    def _merge_metadata(target: Document, source: Document) -> None:
        for field in (
            "from_vector",
            "from_bm25",
            "from_splade",
            "vector_rank",
            "bm25_rank",
            "splade_rank",
            "similarity_score",
            "bm25_score",
            "splade_score",
        ):
            value = source.metadata.get(field)
            if value is not None:
                target.metadata[field] = value
