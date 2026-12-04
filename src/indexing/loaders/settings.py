from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    # Model Image Caption
    Gemini_API_Key  : SecretStr     = Field(repr=False)
    Google_Model    : str           = "gemma-4-26b-a4b-it"
    ChatGroQ_API_Key: SecretStr     = Field(repr=False)
    QUERY_MODEL_NAME: str           = "openai/gpt-oss-120b"
    
    RRF_K           :int            = 60

    # Chunking
    chunk_size   : int = 450
    chunk_overlap: int = 50

    # Embedding
    EMBEDDING_MODEL_NAME: str = "NeuML/pubmedbert-base-embeddings"
    EMBEDDING_DEVICE    : str = "cpu"
    EMBEDDING_BATCH_SIZE: int = 8

    # ChromaDB
    COLLECTION_NAME         : str = "rag_documents"
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_db"
    
    # Reranker
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-base"
    TOP_K              : int = 5
    
    # Retrieval
    RELEVANCE_THRESHOLD: float = 0.0


settings = Settings()
print(settings)  