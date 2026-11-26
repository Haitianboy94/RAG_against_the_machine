from .models import (
    MinimalSource,
    AnsweredQuestion,
    MinimalSearchResults,
    StudentSearchResults
)


class RetrievalEvaluator:
    """Evaluate retrieval accuracy using IoU and Recall@K."""

    def __init__(self, iou_threshold: float = 0.05) -> None:
        if not (iou_threshold >= 0 and iou_threshold <= 1):
            raise ValueError("IoU most be between 0 and 1")

    def calculate_iou(
        self,
        expected: MinimalSource,
        retrieved: MinimalSource
    ) -> float:
        ...

    def is_matching_source(
        self,
        expected: MinimalSource,
        retrieved: MinimalSource
    ) -> bool:
        ...

    def recall_at_k(
        self,
        expected: AnsweredQuestion,
        retrieved: MinimalSearchResults,
        k: int = 5
    ) -> float:
        ...

    def evaluate(
        self,
        expected: list[AnsweredQuestion],
        retrieved: StudentSearchResults
    ) -> float:
        ...