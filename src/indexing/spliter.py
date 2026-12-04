import re
import hashlib

from src.indexing.loaders.settings import settings
from transformers import AutoTokenizer
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


class DocumentSpliter:

    def split_documents_by_headings(self, documents):

        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
            ],
            strip_headers=False,
        )

        result = []

        # Keep heading state separately for each file
        heading_states = {}

        for document in documents:

            file_id = document.metadata.get("file_id")

            if file_id not in heading_states:
                heading_states[file_id] = {
                    "h1": None,
                    "h2": None,
                    "h3": None,
                    "h4": None,
                }

            current_headers = heading_states[file_id]

            sections = header_splitter.split_text(
                document.page_content
            )

            for section in sections:

                section_headers = section.metadata

                if section_headers.get("h1"):# 
                    current_headers["h1"] = section_headers["h1"]
                    current_headers["h2"] = None
                    current_headers["h3"] = None
                    current_headers["h4"] = None

                if section_headers.get("h2"):
                    current_headers["h2"] = section_headers["h2"]
                    current_headers["h3"] = None
                    current_headers["h4"] = None

                if section_headers.get("h3"):
                    current_headers["h3"] = section_headers["h3"]
                    current_headers["h4"] = None

                if section_headers.get("h4"):
                    current_headers["h4"] = section_headers["h4"]

                metadata = {
                    **document.metadata,
                    **{
                        level: value
                        for level, value in current_headers.items()
                        if value is not None
                    },
                }

                section_path = " > ".join(
                    metadata[level]
                    for level in ["h1", "h2", "h3", "h4"]
                    if metadata.get(level)
                )

                metadata["section"] = (
                    section_path or "Unknown"
                )

                result.append(
                    Document(
                        page_content=section.page_content,
                        metadata=metadata,
                    )
                )

        return result

    def split_text_and_tables(self, documents):

        result = []

        for document in documents:

            lines = document.page_content.splitlines()

            text_buffer = []
            i = 0

            def flush_text():

                if text_buffer:

                    content = "\n".join(
                        text_buffer
                    ).strip()

                    if content:

                        result.append(
                            Document(
                                page_content=content,
                                metadata={
                                    **document.metadata,
                                    "content_type": "text",
                                },
                            )
                        )

                    text_buffer.clear()

            while i < len(lines):

                if (
                    i + 1 < len(lines)
                    and "|" in lines[i]
                ):

                    cells = (
                        lines[i + 1]
                        .strip()
                        .strip("|")
                        .split("|")
                    )

                    is_table = (
                        len(cells) >= 2
                        and all(
                            re.fullmatch(
                                r":?-{3,}:?",
                                cell.strip(),
                            )
                            for cell in cells
                        )
                    )

                    if is_table:

                        flush_text()

                        table_lines = [
                            lines[i],
                            lines[i + 1],
                        ]

                        i += 2

                        while i < len(lines):

                            line = lines[i]

                            if (
                                not line.strip()
                                or "|" not in line
                            ):
                                break

                            table_lines.append(line)
                            i += 1

                        result.append(
                            Document(
                                page_content="\n".join(
                                    table_lines
                                ).strip(),
                                metadata={
                                    **document.metadata,
                                    "content_type": "table",
                                },
                            )
                        )

                        continue

                text_buffer.append(lines[i])
                i += 1

            flush_text()

        return result

    def split_documents_to_chunks(
        self,
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    ):

        tokenizer = AutoTokenizer.from_pretrained(
            settings.EMBEDDING_MODEL_NAME
            
        )
        
        def token_length(text: str) -> int:
            return len(
            tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )

        text_splitter = RecursiveCharacterTextSplitter(
            length_function=token_length,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "; ",
                " ",
                "",
            ],
        )

        result = []

        for document in documents:

            content_type = document.metadata.get(
                "content_type"
            )

            if content_type == "text":

                chunks = text_splitter.split_documents(
                    [document]
                )

                result.extend(chunks)

            elif content_type == "table":

                result.append(document)

            else:

                result.append(document)

        return result

    def add_chunk_indices_ids(self, documents):

        grouped_documents = {}

        for document in documents:

            document_id = document.metadata.get(
                "file_id"
            )

            grouped_documents.setdefault(
                document_id,
                []
            ).append(document)

        result = []

        for document_chunks in grouped_documents.values():

            total_chunks = len(document_chunks)

            for chunk_index, chunk in enumerate(
                document_chunks
            ):

                chunk.metadata["chunk_id"] = (
                    hashlib.sha256(
                        chunk.page_content.encode("utf-8")
                    ).hexdigest()
                )

                chunk.metadata["chunk_index"] = chunk_index

                chunk.metadata["total_chunks"] = (
                    total_chunks
                )

                chunk.metadata[
                    "previous_chunk_index"
                ] = (
                    chunk_index - 1
                    if chunk_index > 0
                    else None
                )

                chunk.metadata[
                    "next_chunk_index"
                ] = (
                    chunk_index + 1
                    if chunk_index < total_chunks - 1
                    else None
                )

                result.append(chunk)

        return result