from src.indexing.vector_store import VectorStore
from src.indexing.embeddings import EmbeddingGenerator

from langchain_chroma import Chroma

def retrieve_documents(
    vector_store: VectorStore,
    query: str,
    k: int = 3,
):
    chroma_store = vector_store.vector_store

    results = chroma_store.similarity_search_with_score(
        query=query,
        k=k,
    )

    return results


query = "What is the Cardiomyopathies?"

embedding_generator = EmbeddingGenerator()
embedding_model = embedding_generator.embeddings
vector_store = VectorStore(
    embedding_model=embedding_model
)

results = retrieve_documents(
    vector_store=vector_store,
    query=query,
    k=3,
)


for i, (doc, score) in enumerate(results, start=1):

    print(f"\n--- Document {i} ---")

    print("Score:", score)

    print("\nContent:")
    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)

    print("-" * 80)