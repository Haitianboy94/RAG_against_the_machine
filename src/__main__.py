from langchain_core.documents import Document
from .chunker import DocumentChunker
from .document_loader import DocumentsLoader
from .retrieval import BM25Retriever
from .models import MinimalSource


def main():

    loader = DocumentsLoader("testo")
    documents = loader.load_documents()

    chunker = DocumentChunker()
    chunks = chunker.split_docs(documents)
    sources = []
    for i, chunk in enumerate(chunks):
        source = MinimalSource(
            file_path=chunk.file_path,
            first_character_index=0,
            last_character_index=len(chunk.content),
            content=chunk.content
        )
        sources.append(source)
        retriever = BM25Retriever()
        retriever.build_index(sources)
        
    assert retriever.bm25 is not None
    assert retriever.bm25.corpus_size == len(sources)
    assert retriever.sources == sources

    print("Sources:", len(retriever.sources))
    print("Corpus size:", retriever.bm25.corpus_size)
    print("Document lengths:", retriever.bm25.doc_len)
    print("Average document length:", retriever.bm25.avgdl)
    print("All tests passed!")

        

    # 4. Display and verify each chunk
    # for chunk in chunks:
    #     print("File:", chunk.file_path)
    #     print("Start:", chunk.first_character_index)
    #     print("End:", chunk.last_character_index)
    #     print("Content:", repr(chunk.content))

    #     # Verify character positions
    #     start = chunk.first_character_index
    #     end = chunk.last_character_index

    #     original_doc = next(
    #         doc for doc in documents
    #         if doc.metadata["source"] == chunk.file_path
    #     )

    #     assert original_doc.page_content[start:end] == chunk.content
    #     assert len(chunk.content) <= chunker.chunk_size

    #     print("Validation: PASSED")
    #     print("-" * 40)


if __name__ == "__main__":
    main()
# from .models import MinimalSource
# from .retrieval import BM25Retriever


# def main() -> None:
#     contents = [
#         "Python is a programming language",
#         "GPU memory management",
#         "vLLM supports efficient inference"
#     ]

#     sources = []

#     for index, content in enumerate(contents):
#         source = MinimalSource(
#             file_path=f"test_{index}.py",
#             first_character_index=0,
#             last_character_index=len(content),
#             content=content
#         )
#         sources.append(source)

#     retriever = BM25Retriever()
#     retriever.build_index(sources)

#     assert retriever.bm25 is not None
#     assert retriever.bm25.corpus_size == len(sources)
#     assert retriever.sources == sources

#     print("Sources:", len(retriever.sources))
#     print("Corpus size:", retriever.bm25.corpus_size)
#     print("Document lengths:", retriever.bm25.doc_len)
#     print("Average document length:", retriever.bm25.avgdl)
#     print("All tests passed!")


# if __name__ == "__main__":
#     main()