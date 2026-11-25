from .retrieval import BM25Retriever
from .models import (
    UnansweredQuestion, MinimalSearchResults,
    StudentSearchResults
    )
from tqdm import tqdm


class BatchRetriever:
    """Perform single and batch question retrieval using a BM25 index."""
    def __init__(
        self,
        retriever: BM25Retriever
    ) -> None:
        self.retriever = retriever

    def retrieve_question(
        self,
        question: UnansweredQuestion,
        top_k: int = 5
    ) -> MinimalSearchResults:
        """Retrieve relevant sources for a single question."""
        retrieved_src = self.retriever.search(question.question, top_k)
        mini_search = MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=retrieved_src
        )
        return mini_search

    def retrieve_all(
        self,
        questions: list[UnansweredQuestion],
        top_k: int = 5
    ) -> StudentSearchResults:
        """Retrieve relevant sources for all questions using the BM25 index."""
        if not questions:
            raise ValueError("At least one question is required")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        mini_search_result: list[MinimalSearchResults] = []
        for question in tqdm(questions, desc="Retrieving sources"):
            mini_search_result.append(self.retrieve_question(question, top_k))
        student_result = StudentSearchResults(
            search_results=mini_search_result,
            k=top_k
        )
        return student_result
