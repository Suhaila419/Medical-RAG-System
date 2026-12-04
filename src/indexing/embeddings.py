from src.indexing.loaders.settings import settings
from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingGenerator:
    def __init__(self):
        self.embedding_model_name  = settings.EMBEDDING_MODEL_NAME
        self.embedding_device      = settings.EMBEDDING_DEVICE
        self.embedding_batch_size  = settings.EMBEDDING_BATCH_SIZE
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name  =self.embedding_model_name,
            model_kwargs={"device": self.embedding_device},
            encode_kwargs={ "batch_size": self.embedding_batch_size, "normalize_embeddings": True },
        )
        
    def embeddingQuery(self, query: str):
        return self.embeddings.embed_query(query)
    
