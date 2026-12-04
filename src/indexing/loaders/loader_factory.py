from pathlib import Path

from src.indexing.loaders.pdf_loader import PDFLoader
from src.indexing.loaders.doc_loader import DOCXLoader
from src.indexing.loaders.txt_loader import TXTLoader


class LoaderFactory:

    @staticmethod
    def get_loader(path: str):

        extension = Path(path).suffix.lower()

        loaders = {
            ".pdf": PDFLoader,
            ".docx": DOCXLoader,
            ".txt": TXTLoader,
        }

        loader_class = loaders.get(extension)

        if loader_class is None:
            raise ValueError(
                f"Unsupported file type: {extension}"
            )

        return loader_class(path)