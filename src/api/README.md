# Retriever testing API

FastAPI backend to test, inspect and evaluate the existing retriever. It contains
**no retrieval logic**: requests call `Retriever.retrieval_pipeline_debug`,
`Retriever.retrieve_candidates` and the existing `Reranker`.

## Run

```bash
pip install fastapi uvicorn          # httpx is only needed to run the tests
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
Swagger UI: http://127.0.0.1:8000/docs

Models (embeddings, reranker, Chroma, BM25, SPLADE) load once at startup. If startup
fails the app stays up and `/health` / `/docs` explain why (other endpoints return 503).
The BM25 (and SPLADE) index is built at startup, so restart after indexing; `/health`
warns when the counts differ from ChromaDB.

## Endpoints
| | |
|---|---|
| `GET /`, `GET /health` | info; component status, limits, warnings |
| `POST /retrieve` | final ranking + content + metadata + scores + timings |
| `POST /retrieve/debug` | every stage: vector, bm25, splade, rrf, after_dedup, reranker_input, after_rerank, after_threshold, after_semantic_dedup, final |
| `GET /evaluate/configurations` | evaluable configurations and their `max_k` |
| `POST /evaluate`, `POST /evaluate/compare` | metrics for one / several configurations |
| `GET /corpus/chunks` | browse `chunk_id`s to build a dataset |

`/retrieve` body: `{"query": "...", "top_k": 5, "decomposition": false, "mode": null}`
(`mode`: `bm25|vector|splade|hybrid`, default = configured `RETRIEVAL_MODE`).

## Things the API reports honestly
* **No query rewriting exists in the project**: `rewritten_query` is always `null`.
  `normalized_query` is deterministic normalisation. Decomposition (Groq LLM) is opt-in.
* **`top_k` is capped** by the configured `final_top_k` (`top_k_applied` says what was used).
* **Timings** are `null` for stages that did not run (not `0`). Vector time includes
  embedding the query. `slowest_stage` names the biggest measured stage.
* **Scores are never invented**: each stage carries only its own score; see `score_info`
  (BM25 raw, Chroma cosine relevance, SPLADE dot product, RRF sum, raw cross-encoder logit).
* Stage text comes from a ChromaDB lookup by `chunk_id` (the pipeline's trace holds ids
  and scores only); `content_available=false` marks entries that could not be resolved.

## Evaluation
Dataset (paste it into Swagger as `dataset`):
```json
[{"query": "Example question", "relevant_doc_ids": ["<chunk_id>", "<chunk_id>"]}]
```
1. `GET /corpus/chunks?source=file.pdf` → pick the `chunk_id`s that answer each question.
2. `id_field` chooses what the ids mean: `chunk_id` (default), `file_id` or `source`
   (document-level; chunks of one file collapse into one ranked id).
3. Unknown ids are reported in `warnings` (a typo would otherwise score 0 silently).

Configurations: `bm25`, `vector`, `splade`, `hybrid` (BM25+vector RRF), `hybrid_rerank`,
`hybrid3` (+SPLADE), `hybrid3_rerank`, `pipeline` (full production pipeline incl.
threshold + semantic dedup). Evaluated with `strict=True`: a missing/failing component
fails that configuration instead of silently changing what is measured. `k` larger than
a configuration's `max_k` is rejected (422) rather than silently capped.

Metric definitions (binary relevance, top-K, ids de-duplicated): see
`services/metrics.py` and `metric_definitions` in the responses. MAP = mean of AP@K with
AP divided by `min(#relevant, K)`; MRR uses the same K cutoff.

## Tests
```bash
python -m pytest src/api/tests -q
```
