import logging
import hashlib
import tempfile

from pathlib import Path

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Path as PathParam,
    Request,
    UploadFile,
    status,
    FastAPI,
)

from pydantic import BaseModel

from src.indexing.processor import DocumentProcessor
from src.indexing.vector_store import VectorStore
from src.indexing.embeddings import EmbeddingGenerator


# --------------------------------------------------
# FastAPI App
# --------------------------------------------------

app = FastAPI(
    title="RAG API",
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Initialize Embedding Model and Vector Store
# --------------------------------------------------

embedding_generator = EmbeddingGenerator()

embedding_model = embedding_generator.embeddings

app.state.vector_store = VectorStore(
    embedding_model=embedding_model
)


# --------------------------------------------------
# Router
# --------------------------------------------------

indexing_router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


# --------------------------------------------------
# Response Models
# --------------------------------------------------

class UpdateResponse(BaseModel):
    message: str


class UploadResponse(BaseModel):
    file_name: str
    file_id: str
    file_hash_content: str


class RetrievedDocument(BaseModel):
    rank: int
    score: float
    content: str
    metadata: dict


class RetrieveResponse(BaseModel):
    query: str
    documents: list[RetrievedDocument]


# --------------------------------------------------
# Upload Document
# --------------------------------------------------

@indexing_router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
) -> UploadResponse:

    temp_path: str | None = None

    vector_store = request.app.state.vector_store

    try:

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(file.filename or "").suffix,
        ) as temp_file:

            temp_file.write(file.file.read())
            temp_path = temp_file.name

        path = Path(temp_path)

        file_name = path.name

        file_id = hashlib.sha256(
            path.name.encode("utf-8")
        ).hexdigest()

        file_hash_content = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        # Process document
        DocumentProcessor().document_processing_pipeline(
            path=temp_path,
            vector_store=vector_store,
        )

        return UploadResponse(
            file_name=file_name,
            file_id=file_id,
            file_hash_content=file_hash_content,
        )

    except HTTPException:
        raise "Error occurred while processing the document."

    except Exception:

        logger.exception(
            "Failed to process document: %s",
            file.filename,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process document.",
        )

    finally:

        file.file.close()

        if temp_path:
            Path(temp_path).unlink(
                missing_ok=True
            )


# --------------------------------------------------
# Retrieve Documents with Scores
# --------------------------------------------------

@app.get(
    "/retrieve",
    response_model=RetrieveResponse,
)
def retrieve_documents(
    request: Request,
    query: str,
    k: int = 3,
) -> RetrieveResponse:

    # Get the VectorStore wrapper
    vector_store = request.app.state.vector_store

    # Get the actual Chroma vector store
    chroma_store = vector_store.vector_store

    # Search and return documents with scores
    results = chroma_store.similarity_search_with_score(
        query=query,
        k=k,
    )

    documents = []

    for rank, (doc, score) in enumerate(
        results,
        start=1,
    ):

        documents.append(
            RetrievedDocument(
                rank=rank,
                score=float(score),
                content=doc.page_content,
                metadata=doc.metadata,
            )
        )

    return RetrieveResponse(
        query=query,
        documents=documents,
    )


# --------------------------------------------------
# Update Document
# --------------------------------------------------

@indexing_router.put(
    "/update/{file_id}",
    response_model=UpdateResponse,
)
def update_document(
    request: Request,
    file_id: str = PathParam(
        ...,
        description="The ID of the file to update",
    ),
    file: UploadFile = File(...),
) -> UpdateResponse:

    temp_path: str | None = None

    vector_store_wrapper = request.app.state.vector_store

    # Get the actual Chroma vector store
    chroma_store = vector_store_wrapper.get_vector_store()

    try:

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(file.filename or "").suffix,
        ) as temp_file:

            temp_file.write(file.file.read())
            temp_path = temp_file.name

        # Execute document update pipeline
        message = DocumentProcessor().update_document(
            file_id=file_id,
            new_file_path=temp_path,
            vector_store=chroma_store,
        )

        return UpdateResponse(
            message=message
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Failed to update document ID '%s' with file: %s",
            file_id,
            file.filename,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update document with ID {file_id}.",
        )

    finally:

        file.file.close()

        if temp_path:
            Path(temp_path).unlink(
                missing_ok=True
            )


# --------------------------------------------------
# Include Router
# --------------------------------------------------

app.include_router(indexing_router)