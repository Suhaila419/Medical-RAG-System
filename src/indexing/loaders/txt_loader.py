from datetime import datetime
import hashlib
from pathlib import Path

from langchain_core.documents import Document


class TXTLoader:

    def __init__(self, path: str):
        self.file_path = path

    def load(self) -> list[Document]:
        
        path = Path(self.file_path)

        # Read TXT file
        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        stat = path.stat()
        LINES_PER_PAGE = 50


        # File metadata
        file_metadata = {
            "file_name": path.name,
            "file_size": stat.st_size,

            "created": datetime.fromtimestamp(
                stat.st_ctime
            ).isoformat(),

            "last_modified": datetime.fromtimestamp(
                stat.st_mtime
            ).isoformat(),

            "file_id": hashlib.sha256(
                path.name.encode("utf-8")
            ).hexdigest(),

            "version_id": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),

            "total_pages": (
                     len(text.splitlines()) + LINES_PER_PAGE - 1) // LINES_PER_PAGE,
        }

        # Document metadata
        lines = text.splitlines()

        document_metadata = {
            "title": lines[0] if lines else None,
            "format": "txt",
            "creation_date": None,
            "modification_date": None,
        }

        # Remove empty metadata
        document_metadata = {
            key: value
            for key, value in document_metadata.items()
            if value is not None
        }

        documents = []

        # Create one Document per line
        for page_number, page in enumerate(lines):

            page_content = page

            metadata = {
                "page_number": page_number + 1,
                **file_metadata,
                **document_metadata
            }

            documents.append(
                Document(
                    page_content=page_content,
                    metadata=metadata
                )
            )

        return documents