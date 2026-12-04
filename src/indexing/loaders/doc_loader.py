
from datetime import datetime
import hashlib
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document


class DOCXLoader:

    def __init__(self, path: str):
        self.file_path = path

    def load(self) -> list[Document]:

        path = Path(self.file_path)

        # Read DOCX file
        docx = DocxDocument(path)

        # Extract paragraphs
        paragraphs = [
            paragraph.text.strip()
            for paragraph in docx.paragraphs
            if paragraph.text.strip()
        ]

        text = "\n".join(paragraphs)

        stat = path.stat()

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

            # DOCX does not have reliable physical page count
            "total_pages": None,

            "total_paragraphs": len(paragraphs),
        }

        # Document metadata
        core_properties = docx.core_properties

        document_metadata = {
            "title": core_properties.title or None,
            "format": "docx",
            "creation_date": (
                core_properties.created.isoformat()
                if core_properties.created
                else None
            ),
            "modification_date": (
                core_properties.modified.isoformat()
                if core_properties.modified
                else None
            ),
        }

        # Remove empty metadata
        document_metadata = {
            key: value
            for key, value in document_metadata.items()
            if value is not None
        }

        documents = []

        # Create one Document per paragraph
        for paragraph_number, paragraph in enumerate(paragraphs):

            metadata = {
                "page_number": None,
                "paragraph_number": paragraph_number + 1,
                **file_metadata,
                **document_metadata
            }

            documents.append(
                Document(
                    page_content=paragraph,
                    metadata=metadata
                )
            )

        return documents