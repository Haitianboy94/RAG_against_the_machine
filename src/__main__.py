from langchain_core.documents import Document
from .chunker import DocumentChunker
from .document_loader import DocumentsLoader, DataSetLoader
from .retrieval import BM25Retriever
from .models import MinimalSource, UnansweredQuestion


# def main():

#     loader = DocumentsLoader("testo")
#     documents = loader.load_documents()

#     chunker = DocumentChunker()
#     chunks = chunker.split_docs(documents)
#     sources = []
#     for i, chunk in enumerate(chunks):
#         source = MinimalSource(
#             file_path=chunk.file_path,
#             first_character_index=0,
#             last_character_index=len(chunk.content),
#             content=chunk.content
#         )
#         sources.append(source)
#         retriever = BM25Retriever()
#         retriever.build_index(sources)
        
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

# from .models import MinimalSource
# from .retrieval import BM25Retriever


# from time import perf_counter

# def main() -> None:
#     start = perf_counter()

#     loader = DocumentsLoader("testo")
#     documents = loader.load_documents()

#     print("Documents loaded:", len(documents))

#     chunker = DocumentChunker()
#     chunks = chunker.split_docs(documents)

#     print("Chunks generated:", len(chunks))

#     retriever = BM25Retriever()
#     retriever.build_index(chunks)

#     end = perf_counter()

#     print("Indexed sources:", len(retriever.sources))
#     print(f"Total indexing time: {end - start:.2f} seconds")

#     assert retriever.bm25 is not None
#     assert retriever.bm25.corpus_size == len(chunks)

#     query = "GPU memory"
#     top_k = 5

#     start = perf_counter()
#     results = retriever.search(query, top_k=top_k)
#     end = perf_counter()

#     assert len(results) == min(top_k, len(chunks))

#     print("\nQuery:", query)
#     print(f"Search time: {end - start:.4f} seconds")

#     for index, result in enumerate(results, start=1):
#         assert isinstance(result, MinimalSource)
#         assert result in chunks

#         print(f"\n--- Result {index} ---")
#         print("File:", result.file_path)
#         print("Content:", result.content)
#         print("Start:", result.first_character_index)
#         print("End:", result.last_character_index)

#     print("\nBM25 integration test: PASSED")


# if __name__ == "__main__":
#     main()

def main() -> None:
    loader = DataSetLoader("datasets_public/public/UnansweredQuestions")
    questions = loader.load_dataset()

    assert len(questions) > 0

    for question in questions:
        assert isinstance(question, UnansweredQuestion)
        assert question.question_id.strip()
        assert question.question.strip()

    print("Total questions:", len(questions))

    for question in questions[:5]:
        print("\nID:", question.question_id)
        print("Question:", question.question)

    print("\nDatasetLoader test: PASSED")


if __name__ == "__main__":
    main()