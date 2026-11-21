from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language
    )
from langchain_core.documents import Document
from .models import MinimalSource


class DocumentChunker:
    """Chunks documents based on their types"""
    def __init__(self, chunk_size: int = 2000,
                 chunk_overlap: int = 50) -> None:

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if not (0 <= chunk_overlap < chunk_size <= 2000):
            raise ValueError("Chunk size max is 2000 and overlap must"
                             "be smaller then chunk size"
                             )

    def chunk_python(self, document: Document) -> list[MinimalSource]:
        """Chunk python files"""
        lst_chunk = []

        test_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
        )

        chunks = test_splitter.split_documents([document])
        for ck in chunks:
            chunk = MinimalSource(
                first_character_index=ck.metadata["start_index"],
                last_character_index=ck.metadata["start_index"] +
                len(ck.page_content),
                file_path=ck.metadata["source"],
                content=ck.page_content
            )
            lst_chunk.append(chunk)

        return lst_chunk

    def chunk_text(self, document: Document) -> list[MinimalSource]:
        """Chunk .txt and .md files"""
        lst_chunk = []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
        )
        chunks = text_splitter.split_documents([document])

        for ck in chunks:
            chunk = MinimalSource(
                first_character_index=ck.metadata["start_index"],
                last_character_index=ck.metadata["start_index"] +
                len(ck.page_content),
                file_path=ck.metadata["source"],
                content=ck.page_content
            )
            lst_chunk.append(chunk)

        return lst_chunk

    def split_docs(self, documents: list[Document]) -> list[MinimalSource]:
        """A trie of types of files"""
        all_chunks = []

        for doc in documents:
            if doc.metadata["source"].endswith(".py"):
                all_chunks.extend(self.chunk_python(doc))
            elif doc.metadata["source"].endswith((".md", ".txt")):
                all_chunks.extend(self.chunk_text(doc))
        return all_chunks


