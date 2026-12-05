from langchain_core.documents import Document
from src.indexing.loaders.base import BaseLoader
from src.indexing.loaders.loader_factory import LoaderFactory  # noqa: F401


class DocumentLoader :
    def load_data(self, loader: BaseLoader) -> list[Document]:
        return loader.load()