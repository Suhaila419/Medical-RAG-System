from langchain_core.documents import Document
from src.indexing.loaders.base import BaseLoader

class DocumentLoader :
    def load_data(self, loader: BaseLoader) -> list[Document]:
        return loader.load()