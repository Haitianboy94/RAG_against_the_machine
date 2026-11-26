from .retrieval import BM25Retriever
from .models import (
    UnansweredQuestion, MinimalSearchResults,
    StudentSearchResults, Chunk, MinimalSource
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

        mini_source_chunk: list[MinimalSource] = []

        retrieved_src = self.retriever.search(question.question, top_k)
        for chunk in retrieved_src:
            mini_source_chunk.append(self._to_minimal_source(chunk))

        mini_search = MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=mini_source_chunk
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

    def _to_minimal_source(self, chunk: Chunk) -> MinimalSource:
        """Convert a document chunk into a source location."""

        mini_source: MinimalSource = MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index
        )
        return mini_source