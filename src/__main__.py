from langchain_core.documents import Document
from .chunker import DocumentChunker
from .document_loader import DocumentsLoader


def main():

    loader = DocumentsLoader("testo")
    documents = loader.load_documents()

    chunker = DocumentChunker()
    chunks = chunker.split_docs(documents)

    # 4. Display and verify each chunk
    for chunk in chunks:
        print("File:", chunk.file_path)
        print("Start:", chunk.first_character_index)
        print("End:", chunk.last_character_index)
        print("Content:", repr(chunk.content))

        # Verify character positions
        start = chunk.first_character_index
        end = chunk.last_character_index

        original_doc = next(
            doc for doc in documents
            if doc.metadata["source"] == chunk.file_path
        )

        assert original_doc.page_content[start:end] == chunk.content
        assert len(chunk.content) <= chunker.chunk_size

        print("Validation: PASSED")
        print("-" * 40)


if __name__ == "__main__":
    main()