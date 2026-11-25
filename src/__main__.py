from langchain_core.documents import Document
from .chunker import DocumentChunker
from .document_loader import DocumentsLoader, DataSetLoader
from .retrieval import BM25Retriever
from .models import MinimalSource, UnansweredQuestion, MinimalSearchResults, StudentSearchResults
from .batch_retriever import BatchRetriever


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
    # Load and chunk documents
    loader = DocumentsLoader("vllm-0.10.1")
    documents = loader.load_documents()

    chunker = DocumentChunker()
    chunks = chunker.split_docs(documents)

    # Build BM25 index
    retriever = BM25Retriever()
    retriever.build_index(chunks)

    # Load questions
    dataset = DataSetLoader(
        "datasets_public/public/UnansweredQuestions"
    )
    questions = dataset.load_dataset()

    # Create batch retriever
    batch = BatchRetriever(retriever)

    # Retrieve sources for one question
    question = questions[0]
    result = batch.retrieve_question(question, top_k=5)

    # Validate result
    assert isinstance(result, MinimalSearchResults)
    assert result.question_id == question.question_id
    assert result.question == question.question
    assert len(result.retrieved_sources) == 5

    # Display results
    print("Question ID:", result.question_id)
    print("Question:", result.question)

    for index, source in enumerate(result.retrieved_sources, start=1):
        print(f"\nSource {index}")
        print("File:", source.file_path)
        print("Start:", source.first_character_index)
        print("End:", source.last_character_index)
        print("Content:", source.content[:300])

    batch = BatchRetriever(retriever)

    result = batch.retrieve_all(questions, top_k=5)

    assert isinstance(result, StudentSearchResults)
    assert result.k == 5
    assert len(result.search_results) == len(questions)

    for question, search_result in zip(questions, result.search_results):
        assert isinstance(search_result, MinimalSearchResults)
        assert search_result.question_id == question.question_id
        assert search_result.question == question.question
        assert len(search_result.retrieved_sources) == min(5, len(chunks))

    print("Total questions:", len(questions))
    print("Total results:", len(result.search_results))
    print("Top K:", result.k)
    print("BatchRetriever test: PASSED")

    print("\nSingle question retrieval test: PASSED")


if __name__ == "__main__":
    main()