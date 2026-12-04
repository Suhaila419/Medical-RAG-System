"""Builds the real, long-lived components (called once at API startup).

This mirrors how the project already wires things together
(``EmbeddingGenerator`` -> ``VectorStore`` -> ``Retriever`` and
``RerankerModel``); it adds no retrieval logic. Imports are inside the
function so importing the API never loads a model.
"""

from __future__ import annotations

import logging

from src.api.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)


def build_default_service() -> RetrievalService:
    from src.indexing.embeddings import EmbeddingGenerator
    from src.indexing.vector_store import VectorStore
    from src.retrieval.reranker import RerankerModel
    from src.retrieval.retriever import Retriever

    logger.info("Loading embedding model...")
    embeddings = EmbeddingGenerator().embeddings
    vector_store = VectorStore(embedding_model=embeddings)

    logger.info("Building retriever (settings from RetrievalConfig.from_settings)...")
    retriever = Retriever(vector_store=vector_store)

    logger.info("Loading reranker model...")
    reranker_model = RerankerModel()

    service = RetrievalService(
        retriever=retriever,
        reranker_model=reranker_model,
        vector_store=vector_store,
    )
    service.warmup()
    return service
