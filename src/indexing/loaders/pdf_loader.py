import hashlib
from datetime import datetime
from pathlib import Path

import pymupdf
import pymupdf4llm
from langchain_core.documents import Document


class PDFLoader:

    def __init__(self, path: str):
        self.file_path = path

    def load(self):

        path = Path(self.file_path)

        # Extract PDF pages
        pages = pymupdf4llm.to_markdown(
            path,
            page_chunks=True,
            header=False,
            footnote=False,
            show_progress=False
        )

        # Read PDF metadata
        with pymupdf.open(path) as pdf:

            pdf_metadata = pdf.metadata or {}
            stat = path.stat()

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
                "version_id" : hashlib.sha256( # 2026 - 2025
                    path.read_bytes()
                ).hexdigest(),
                "total_pages": len(pdf),
            }

            document_metadata = {
                "title": pdf_metadata.get("title"),
                "format":"pdf",
                "creation_date": pdf_metadata.get("creationDate"),
                "modification_date": pdf_metadata.get("modDate"),
            }

        # Remove empty metadata
        document_metadata = {
            key: value
            for key, value in document_metadata.items()
            if value is not None
        }

        documents = []

        for page_number, page in enumerate(pages):

            # page_chunks=True returns a dictionary
            page_content = page["text"]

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