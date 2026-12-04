```
Query
  ↓
Filter #
  ↓
Candidate retrieval  (RETRIEVAL_MODE)
  ├─ bm25    BM25 keyword search
  ├─ vector  ChromaDB semantic search
  ├─ splade  SPLADE learned-sparse search
  └─ hybrid  vector + BM25 + SPLADE  →  weighted RRF
  ↓
Deduplicate
  ↓
Reranker
  ↓
Threshold
  ↓
Context Expansion #
  ↓
Best list[Document]
```

See `SPLADE.md` for the SPLADE setup, configuration and operations.
