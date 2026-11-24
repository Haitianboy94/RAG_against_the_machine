from .models import MinimalSource
from rank_bm25 import BM25Okapi
from pathlib import Path
import json
DIR_PATH_UNANSWER_QUESTION = Path("datasets_public/public/UnansweredQuestions")


class BM25Retriever:

    def __init__(self) -> None:
        self.source: list[MinimalSource] = []
        self.bm25: BM25Okapi | None = None

    def tokenize(self, text: str) -> list[str]:
        tokenize_document = []
        for question in self.questions_list:
            tokens = question.lower().split()
            tokenize_document.append(tokens)
        return tokenize_document

    def build_index(self, sources: list[MinimalSource]) -> None:
        ...

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[MinimalSource]:
        ...

