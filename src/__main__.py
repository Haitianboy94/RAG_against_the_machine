# from langchain_core.documents import Document
# from .chunker import DocumentChunker
# from .document_loader import DocumentsLoader, DataSetLoader
# from .retrieval import BM25Retriever
# from .models import MinimalSource, UnansweredQuestion, MinimalSearchResults, StudentSearchResults, AnsweredQuestion
# from .batch_retriever import BatchRetriever
# from .export_results import ResultsExporter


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

# def main() -> None:
    # Load and chunk documents
    # loader = DocumentsLoader("data/raw/vllm-0.10.1")
    # documents = loader.load_documents()

    # chunker = DocumentChunker()
    # chunks = chunker.split_docs(documents)

    # # Build BM25 index
    # retriever = BM25Retriever()
    # retriever.build_index(chunks)

    # # Load questions
    # dataset = DataSetLoader(
    #     "datasets_public/public/UnansweredQuestions"
    # )
    # questions = dataset.load_dataset()

    # # Create batch retriever
    # batch = BatchRetriever(retriever)

    # # Retrieve sources for one question
    # question = questions[0]
    # result = batch.retrieve_question(question, top_k=5)

    # # Validate result
    # assert isinstance(result, MinimalSearchResults)
    # assert result.question_id == question.question_id
    # assert result.question == question.question
    # assert len(result.retrieved_sources) == 5

    # # Display results
    # print("Question ID:", result.question_id)
    # print("Question:", result.question)

    # for index, source in enumerate(result.retrieved_sources, start=1):
    #     print(f"\nSource {index}")
    #     print("File:", source.file_path)
    #     print("Start:", source.first_character_index)
    #     print("End:", source.last_character_index)

    # batch = BatchRetriever(retriever)

    # result = batch.retrieve_all(questions, top_k=5)

    # assert isinstance(result, StudentSearchResults)
    # assert result.k == 5
    # assert len(result.search_results) == len(questions)

    # for question, search_result in zip(questions, result.search_results):
    #     assert isinstance(search_result, MinimalSearchResults)
    #     assert search_result.question_id == question.question_id
    #     assert search_result.question == question.question
    #     assert len(search_result.retrieved_sources) == min(5, len(chunks))

    # # print("Total questions:", len(questions))
    # # print("Total results:", len(result.search_results))
    # # print("Top K:", result.k)
    # # print("BatchRetriever test: PASSED")

    # # print("\nSingle question retrieval test: PASSED")
    # exporter = ResultsExporter()

    # file_path = exporter.export_search_results(
    #     result,
    #     "search_results.json"
    # )

    # # Verify that the file exists
    # assert file_path.exists()
    # assert file_path.is_file()

    # # Verify that the file is not empty
    # assert file_path.stat().st_size > 0

    # # Read the exported JSON
    # json_content = file_path.read_text(encoding="utf-8")

    # # Convert JSON back into a Pydantic object
    # loaded_results = StudentSearchResults.model_validate_json(
    #     json_content
    # )

    # # Verify that no information was lost
    # assert loaded_results == result

    # print("Output file:", file_path)
    # print("File size:", file_path.stat().st_size, "bytes")
    # print("Total questions:", len(loaded_results.search_results))
    # print("Top K:", loaded_results.k)
    # print("ResultsExporter test: PASSED")
    
    # for search_result in result.search_results:
    #     for source in search_result.retrieved_sources:
    #         assert type(source) is MinimalSource
    #         assert not hasattr(source, "content")

    #         assert source.first_character_index >= 0

    #         assert source.last_character_index > (
    #             source.first_character_index
    #         )

    #         assert (
    #             source.last_character_index
    #             - source.first_character_index
    #         ) <= 2000

    #         assert source.file_path.startswith(
    #             "data/raw/vllm-0.10.1/"
    #         )

    # print("Source location validation: PASSED")
#     loader = DataSetLoader(
#         "datasets_public/public/AnsweredQuestions"
#     )

#     questions = loader.load_answered_dataset()

#     assert questions

#     for question in questions:
#         assert isinstance(question, AnsweredQuestion)
#         assert question.question_id
#         assert question.question
#         assert question.answer
#         assert question.sources

#         for source in question.sources:
#             assert isinstance(source, MinimalSource)
#             assert not hasattr(source, "content")

#     print("Total answered questions:", len(questions))
#     print("Question:", questions[0].question)
#     print("Answer:", questions[0].answer)
#     print("Sources:", questions[0].sources)

#     print("Answered dataset test: PASSED")


# if __name__ == "__main__":
#     main()

from .evaluator import RetrievalEvaluator
from .models import (
    MinimalSource,
    AnsweredQuestion,
    MinimalSearchResults,
    StudentSearchResults
)
from math import isclose


def main() -> None:
    evaluator = RetrievalEvaluator()

    source1 = MinimalSource(
        file_path="config.py",
        first_character_index=0,
        last_character_index=100
    )

    source2 = MinimalSource(
        file_path="engine.py",
        first_character_index=0,
        last_character_index=100
    )

    question1 = AnsweredQuestion(
        question_id="q1",
        question="Question one",
        answer="Answer one",
        sources=[source1]
    )

    question2 = AnsweredQuestion(
        question_id="q2",
        question="Question two",
        answer="Answer two",
        sources=[source1, source2]
    )

    question3 = AnsweredQuestion(
        question_id="q3",
        question="Question three",
        answer="Answer three",
        sources=[source2]
    )

    expected = [question1, question2, question3]

    result1 = MinimalSearchResults(
        question_id="q1",
        question=question1.question,
        retrieved_sources=[source1]
    )

    result2 = MinimalSearchResults(
        question_id="q2",
        question=question2.question,
        retrieved_sources=[source1]
    )

    result3 = MinimalSearchResults(
        question_id="q3",
        question=question3.question,
        retrieved_sources=[]
    )

    retrieved = StudentSearchResults(
        search_results=[result3, result1, result2],
        k=5
    )

    average = evaluator.evaluate(expected, retrieved)

    assert isclose(average, 0.5)

    print(f"Average Recall@5: {average:.2%}")
    print("Evaluator test: PASSED")


if __name__ == "__main__":
    main()