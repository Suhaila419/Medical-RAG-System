from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

from src.indexing.loaders.settings import settings

DEFAULT_SPLADE_MODEL = "naver/splade-cocondenser-ensembledistil"
_FUSION_METHODS = ("vector", "bm25", "splade")


class RetrievalMode(str, Enum):
    BM25 = "bm25"
    VECTOR = "vector"
    SPLADE = "splade"
    HYBRID = "hybrid"

    @classmethod
    def parse(cls, value: "RetrievalMode | str") -> "RetrievalMode":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            valid = ", ".join(mode.value for mode in cls)
            raise ValueError(
                f"Invalid retrieval mode {value!r}. Expected one of: {valid}."
            ) from None


def _parse_methods(value: Iterable[str] | str) -> tuple[str, ...]:
    """Accept ``"vector,bm25"`` or an iterable; return a validated tuple."""

    if isinstance(value, str):
        value = [part for part in value.replace(";", ",").split(",")]
    methods = tuple(
        dict.fromkeys(str(m).strip().lower() for m in value if str(m).strip())
    )
    unknown = [m for m in methods if m not in _FUSION_METHODS]
    if unknown:
        raise ValueError(
            f"Unknown hybrid method(s) {unknown}; "
            f"expected a subset of {list(_FUSION_METHODS)}."
        )
    if not methods:
        raise ValueError("hybrid_methods must contain at least one method.")
    return methods


@dataclass(frozen=True)
class RetrievalConfig:
    vector_candidate_k: int
    bm25_candidate_k: int

    reranker_input_k: int
    reranker_output_k: int

    final_top_k: int

    rrf_k: int
    relevance_threshold: float | None
    semantic_dedup_threshold: float 
    lexical_dedup_threshold: float

    bm25_min_score: float = 0.0
    parallel_retrieval: bool = False
    reranker_batch_size: int | None = None

    # --- Retrieval mode -------------------------------------------------
    # One of: "bm25", "vector", "splade", "hybrid".
    retrieval_mode: RetrievalMode | str = RetrievalMode.HYBRID

    # --- Hybrid fusion (RRF) --------------------------------------------
    # Which branches take part in "hybrid" mode, and how much each counts.
    # ``rrf_weights`` maps method name -> multiplier (missing = 1.0, 0 = off).
    hybrid_methods: tuple[str, ...] | str = _FUSION_METHODS
    rrf_weights: Mapping[str, float] = field(default_factory=dict)
    # False: a failing hybrid branch is logged and skipped (only if at least
    # one branch still works). True: any branch failure aborts the query.
    hybrid_fail_fast: bool = False

    # --- SPLADE ---------------------------------------------------------
    splade_candidate_k: int = 10
    splade_min_score: float = 0.0
    splade_model_name: str = DEFAULT_SPLADE_MODEL
    splade_device: str | None = None  # None = cuda if available, else cpu
    splade_batch_size: int = 8
    splade_doc_max_length: int = 512
    splade_query_max_length: int = 128
    splade_doc_min_weight: float = 0.0
    splade_index_dir: str | None = "./splade_index"  # None = memory only
    splade_auto_refresh: bool = False

    def __post_init__(self):
        # Frozen dataclass: normalise through object.__setattr__.
        object.__setattr__(
            self, "retrieval_mode", RetrievalMode.parse(self.retrieval_mode)
        )
        object.__setattr__(
            self, "hybrid_methods", _parse_methods(self.hybrid_methods)
        )

        weights = {str(k).lower(): float(v) for k, v in self.rrf_weights.items()}
        unknown = set(weights) - set(_FUSION_METHODS)
        if unknown:
            raise ValueError(
                f"Unknown rrf_weights key(s) {sorted(unknown)}; "
                f"expected a subset of {list(_FUSION_METHODS)}."
            )
        if any(w < 0 for w in weights.values()):
            raise ValueError("rrf_weights values must be >= 0.")
        object.__setattr__(self, "rrf_weights", weights)

        if self.rrf_k < 0:
            raise ValueError("rrf_k must be >= 0.")
        for name in (
            "vector_candidate_k",
            "bm25_candidate_k",
            "splade_candidate_k",
            "reranker_input_k",
            "final_top_k",
            "splade_batch_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1.")
        if self.splade_doc_min_weight < 0 or self.splade_min_score < 0:
            raise ValueError("splade weight / score thresholds must be >= 0.")

    @classmethod
    def from_settings(cls) -> "RetrievalConfig":
        legacy_top_k = settings.TOP_K

        return cls(
            vector_candidate_k=getattr(
                settings,
                "VECTOR_CANDIDATE_K",
                legacy_top_k,
            ),
            lexical_dedup_threshold=getattr(
                settings,
                "LEXICAL_DEDUP_THRESHOLD",
                0.60,
            ),
            bm25_candidate_k=getattr(
                settings,
                "BM25_CANDIDATE_K",
                legacy_top_k,
            ),
            reranker_input_k=getattr(
                settings,
                "RERANKER_INPUT_K",
                legacy_top_k,
            ),
            reranker_output_k=getattr(
                settings,
                "RERANKER_OUTPUT_K",
                legacy_top_k,
            ),
            final_top_k=getattr(
                settings,
                "FINAL_TOP_K",
                legacy_top_k,
            ),
            rrf_k=settings.RRF_K,
            relevance_threshold=settings.RELEVANCE_THRESHOLD,
            semantic_dedup_threshold=getattr(
                settings,
                "SEMANTIC_DEDUP_THRESHOLD",
                0.94,
            ),
            bm25_min_score=getattr(
                settings,
                "BM25_MIN_SCORE",
                0.0,
            ),
            parallel_retrieval=getattr(
                settings,
                "PARALLEL_RETRIEVAL",
                False,
            ),
            reranker_batch_size=getattr(
                settings,
                "RERANKER_BATCH_SIZE",
                None,
            ),
            retrieval_mode=getattr(
                settings,
                "RETRIEVAL_MODE",
                RetrievalMode.HYBRID,
            ),
            hybrid_methods=getattr(
                settings,
                "HYBRID_METHODS",
                _FUSION_METHODS,
            ),
            rrf_weights={
                "vector": getattr(settings, "RRF_WEIGHT_VECTOR", 1.0),
                "bm25": getattr(settings, "RRF_WEIGHT_BM25", 1.0),
                "splade": getattr(settings, "RRF_WEIGHT_SPLADE", 1.0),
            },
            hybrid_fail_fast=getattr(
                settings,
                "HYBRID_FAIL_FAST",
                False,
            ),
            splade_candidate_k=getattr(
                settings,
                "SPLADE_CANDIDATE_K",
                legacy_top_k,
            ),
            splade_min_score=getattr(
                settings,
                "SPLADE_MIN_SCORE",
                0.0,
            ),
            splade_model_name=getattr(
                settings,
                "SPLADE_MODEL_NAME",
                DEFAULT_SPLADE_MODEL,
            ),
            splade_device=getattr(
                settings,
                "SPLADE_DEVICE",
                None,
            ),
            splade_batch_size=getattr(
                settings,
                "SPLADE_BATCH_SIZE",
                8,
            ),
            splade_doc_max_length=getattr(
                settings,
                "SPLADE_DOC_MAX_LENGTH",
                512,
            ),
            splade_query_max_length=getattr(
                settings,
                "SPLADE_QUERY_MAX_LENGTH",
                128,
            ),
            splade_doc_min_weight=getattr(
                settings,
                "SPLADE_DOC_MIN_WEIGHT",
                0.0,
            ),
            splade_index_dir=getattr(
                settings,
                "SPLADE_INDEX_DIR",
                "./splade_index",
            ),
            splade_auto_refresh=getattr(
                settings,
                "SPLADE_AUTO_REFRESH",
                False,
            ),
        )