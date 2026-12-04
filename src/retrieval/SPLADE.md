# SPLADE retrieval

Four retrieval modes, selected with `RETRIEVAL_MODE` (or per call with
`retrieval_pipeline(..., mode="splade")`):

| mode     | what runs                                                    |
|----------|--------------------------------------------------------------|
| `bm25`   | `Bm25Retriever` (unchanged)                                  |
| `vector` | `VectorRetriever` / ChromaDB (unchanged)                     |
| `splade` | `SpladeRetriever` – learned sparse retrieval                 |
| `hybrid` | all of `HYBRID_METHODS`, merged with weighted RRF (default: vector, bm25, splade) |

## How SPLADE is wired in

* The corpus is the set of chunks **already in ChromaDB**. No chunking or
  metadata code is duplicated and `src/indexing` is untouched.
* `SpladeEncoder` encodes chunks and queries with the *same* model. Chunks longer
  than `SPLADE_DOC_MAX_LENGTH` tokens are split into windows and max-merged, so
  nothing is silently cut off (the chunker counts tokens with the embedding
  model's tokenizer, which can differ from SPLADE's).
* `SpladeIndex` = a sparse matrix + Chroma record ids, cached at
  `SPLADE_INDEX_DIR/<collection>/<model>/splade_index.npz`. It stores a
  *signature* (model name, vocab size, vocab hash, max length, min weight); a
  cache that does not match the running encoder is discarded and rebuilt.
* Hits are returned with text and metadata read back from Chroma, plus
  `from_splade`, `splade_rank`, `splade_score`.

## Settings (add to `src/config/settings.py`)

All have defaults, so nothing is required. Because the project's settings class
only reads declared fields, declare the ones you want to control from `.env`:

```python
RETRIEVAL_MODE: str = "hybrid"                 # bm25 | vector | splade | hybrid
HYBRID_METHODS: str = "vector,bm25,splade"     # which branches join the fusion
RRF_WEIGHT_VECTOR: float = 1.0
RRF_WEIGHT_BM25: float = 1.0
RRF_WEIGHT_SPLADE: float = 1.0                 # 0 disables a branch
HYBRID_FAIL_FAST: bool = False                 # True: any branch error aborts the query

SPLADE_MODEL_NAME: str = "naver/splade-cocondenser-ensembledistil"
SPLADE_CANDIDATE_K: int = 10
SPLADE_MIN_SCORE: float = 0.0
SPLADE_DEVICE: str | None = None               # None = cuda if available else cpu
SPLADE_BATCH_SIZE: int = 8                     # memory ~ batch * seq_len * vocab * 4 bytes
SPLADE_DOC_MAX_LENGTH: int = 512
SPLADE_QUERY_MAX_LENGTH: int = 128
SPLADE_DOC_MIN_WEIGHT: float = 0.0             # >0 prunes tiny weights to shrink the index
SPLADE_INDEX_DIR: str | None = "./splade_index"   # None = memory only
SPLADE_AUTO_REFRESH: bool = False
```
(`RRF_K` already exists and is reused.)

## Operations

* **Dependencies:** `torch`, `transformers` (already used) and `scipy` (new, declare it).
* **First start encodes the whole corpus.** Prebuild it:
  `python -m src.retrieval.splade_cli build`. Later runs only encode new chunks.
* **Keeping in sync:** like the existing BM25 index, SPLADE is built when the
  process starts. After uploads call `retriever.refresh_splade()` (cheap,
  incremental), or set `SPLADE_AUTO_REFRESH=true` to check Chroma on each query.
* **Switching model:** change `SPLADE_MODEL_NAME`; the old cache is ignored and a
  new one is built in its own folder.
* **Licence:** the default `naver/splade-*` weights are published under a
  non-commercial licence. Check it for your use case, or set another SPLADE
  checkpoint in `SPLADE_MODEL_NAME`.
* **Failure behaviour:** in `hybrid`, a branch that fails (at startup or per
  query) is logged, recorded in `trace["branch_errors"]` and skipped while the
  others continue. In `bm25` / `vector` / `splade` modes errors propagate.
