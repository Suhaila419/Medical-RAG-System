import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.indexing.loaders.settings import settings as indexing_settings
from src.indexing.spliter import DocumentSpliter
from src.indexing.vector_store import VectorStore
from src.retrieval.config import RetrievalConfig

CORPUS = [
    ("cardio.pdf", "Cardiac arrest requires immediate defibrillation and CPR."),
    ("cardio.pdf", "The heart pumps blood through the body every minute."),
    ("renal.pdf", "Renal failure is managed with dialysis and fluid control."),
    ("diabetes.pdf", "Glucose levels should be monitored daily in diabetes."),
    ("misc.pdf", "The quick brown fox jumps over the lazy dog."),
]


def make_chunks(rows):
    docs = [
        Document(page_content=text,
                 metadata={"source": src, "file_id": src, "page": 1, "section": "S"})
        for src, text in rows
    ]
    return DocumentSpliter().add_chunk_indices_ids(docs)


def make_store(tmp_path, monkeypatch, rows=CORPUS, name="rag_test"):
    monkeypatch.setattr(indexing_settings, "CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setattr(indexing_settings, "COLLECTION_NAME", name)
    store = VectorStore(embedding_model=DeterministicFakeEmbedding(size=32))
    if rows:
        add_rows(store, rows)
    return store


def add_rows(store, rows):
    chunks = make_chunks(rows)
    ids = store.generate_chunks_ids(chunks)
    return store.add_new_documents(store.get_vector_store(), chunks, ids)


def make_config(tmp_path=None, **overrides):
    base = dict(
        vector_candidate_k=5, bm25_candidate_k=5, reranker_input_k=10,
        reranker_output_k=10, final_top_k=10, rrf_k=60, relevance_threshold=None,
        semantic_dedup_threshold=0.9999, lexical_dedup_threshold=0.999,
        splade_candidate_k=5,
        splade_index_dir=str(tmp_path / "splade") if tmp_path else None,
    )
    base.update(overrides)
    return RetrievalConfig(**base)
