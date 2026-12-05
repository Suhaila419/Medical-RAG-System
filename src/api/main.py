"""FastAPI application for testing, evaluating and inspecting the retriever.

Run::

    uvicorn src.api.main:app --host 127.0.0.1 --port 8000

Swagger UI: http://127.0.0.1:8000/docs

All models (embeddings, reranker, vector store, BM25/SPLADE indexes) are loaded
once in the lifespan handler and reused by every request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.config import ApiSettings
from src.api.routes import documents, evaluation, retrieval, system
from src.api.services.document_service import DocumentService
from src.api.services.evaluation_service import EvaluationService
from src.api.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

DESCRIPTION = """
Test, evaluate and visualise the existing RAG retriever.

* **/documents** - upload a PDF (indexed + searchable immediately), list, inspect, delete
* **/retrieve** - final ranked chunks, scores and timings
* **/retrieve/debug** - every pipeline stage separately
* **/evaluate**, **/evaluate/compare** - Precision/Recall/F1/MRR/MAP/NDCG/Hit rate
* **/corpus/chunks** - find chunk ids for an evaluation dataset

No retrieval logic lives here: requests call the project's `Retriever`.
"""


def create_app(
    service_factory: Callable[[], RetrievalService] | None = None,
    api_settings: ApiSettings | None = None,
) -> FastAPI:
    """Application factory.

    ``service_factory`` builds the long-lived components; the default builds
    the real ones from the project's settings. Tests inject their own.
    ``api_settings`` (documents directory, upload limit) defaults to the
    ``API_*`` environment variables.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        factory = service_factory
        if factory is None:
            from src.api.container import build_default_service

            factory = build_default_service
        try:
            service = factory()
            app.state.retrieval_service = service
            app.state.evaluation_service = EvaluationService(service)
            app.state.init_error = None
            app.state.document_service = None
            app.state.documents_error = None
            try:
                app.state.document_service = DocumentService(
                    vector_store=service.vector_store,
                    retrieval_service=service,
                    settings=api_settings or ApiSettings.from_env(),
                )
            except Exception as exc:
                # Retrieval keeps working; only /documents is unavailable.
                logger.exception("Document service failed to initialise.")
                app.state.documents_error = f"{type(exc).__name__}: {exc}"
            logger.info("Retrieval API ready.")
        except Exception as exc:
            # Keep the app up so /docs and /health can explain what is wrong.
            logger.exception("Retrieval components failed to initialise.")
            app.state.retrieval_service = None
            app.state.evaluation_service = None
            app.state.document_service = None
            app.state.init_error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(
        title="RAG Retriever Testing API",
        version="1.0.0",
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.include_router(system.router)
    app.include_router(documents.router)
    app.include_router(retrieval.router)
    app.include_router(evaluation.router)
    return app


app = create_app()
