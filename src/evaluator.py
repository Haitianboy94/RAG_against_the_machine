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
        
        if expected.file_path == retrieved.file_path:
            return True
        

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