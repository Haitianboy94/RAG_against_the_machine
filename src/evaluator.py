from .models import (
    MinimalSource,
    AnsweredQuestion,
    MinimalSearchResults,
    StudentSearchResults
)


class RetrievalEvaluator:
    """Evaluate retrieval accuracy using IoU and Recall@K."""

    def __init__(self, iou_threshold: float = 0.05) -> None:
        self.iou_threshold = iou_threshold
        if not (self.iou_threshold >= 0 and self.iou_threshold <= 1):
            raise ValueError("IoU most be between 0 and 1")

    def calculate_iou(
        self,
        expected: MinimalSource,
        retrieved: MinimalSource
    ) -> float:

        i = max(0, min(expected.last_character_index,
                       retrieved.last_character_index)
                - max(expected.first_character_index,
                      retrieved.first_character_index)
                )

        l1 = expected.last_character_index - expected.first_character_index
        l2 = retrieved.last_character_index - retrieved.first_character_index
        u = l1 + l2 - i
        IoU = i / u
        return IoU

    def is_matching_source(
        self,
        expected: MinimalSource,
        retrieved: MinimalSource
    ) -> bool:
        """chech if matching sources"""
        if (
            expected.file_path == retrieved.file_path and
            self.calculate_iou(expected, retrieved) >= self.iou_threshold
             ):
            return True
        return False

    def recall_at_k(
        self,
        expected: AnsweredQuestion,
        retrieved: MinimalSearchResults,
        k: int = 5
    ) -> float:
        """Recall calculation"""
        counter = 0
        if expected.question_id != retrieved.question_id:
            raise ValueError("Question ID doesn't match")

        if k < 0:
            raise ValueError("K cannot be negative")

        if not expected.sources:
            raise ValueError("Empty sources")

        for source in expected.sources:
            for src in retrieved.retrieved_sources[:k]:
                if self.is_matching_source(source, src):
                    counter = counter + 1
                    break
        recall = counter / len(expected.sources)
        return recall

    def evaluate(
        self,
        expected: list[AnsweredQuestion],
        retrieved: StudentSearchResults
    ) -> float:
        """Calculate the average Recall@K across all questions."""
        retrieved_questions: dict[str, MinimalSearchResults] = {}
        total_recall: float = 0.0

        if not expected:
            raise ValueError("We need a list of answered questions")
        if retrieved.k < 0:
            raise ValueError("K cannot be negative")

        for retrieved_question in retrieved.search_results:
            if retrieved_question.question_id in retrieved_questions:
                raise ValueError("Duplicate question ID")
            retrieved_questions[
                retrieved_question.question_id
                ] = retrieved_question

        for expected_question in expected:
            if expected_question.question_id not in retrieved_questions:
                raise ValueError("Missing retrieved question")

            matched_question = retrieved_questions[
                expected_question.question_id
                ]

            recall = self.recall_at_k(
                expected_question,
                matched_question,
                retrieved.k
                )

            total_recall += recall

        average_recall = total_recall / len(expected)
        return average_recall
