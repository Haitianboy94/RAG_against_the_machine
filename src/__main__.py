from langchain_core.documents import Document
from .chunker import DocumentChunker


def main():
    # 1. Create a test document
    documents = [
                Document(
                    page_content="def hello():\n    print('Hello')",
                    metadata={"source": "example.py"}
                ),
                Document(
                    page_content="# Introduction\nThis is Markdown.",
                    metadata={"source": "README.md"}
                ),
                Document(
                    page_content="This is a plain text document.",
                    metadata={"source": "notes.txt"}
                )
            ]

    # 2. Initialize the chunker
    doc_chunk = DocumentChunker(100, 10)

    # 3. Split the document
    chunks = doc_chunk.split_docs(documents)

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
        assert len(chunk.content) <= 100

        print("Validation: PASSED")
        print("-" * 40)


if __name__ == "__main__":
    main()