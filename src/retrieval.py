from .models import MinimalSource
from rank_bm25 import BM25Okapi
from pathlib import Path
import json

_DATA_QUERY_PATH = Path("/datasets_public/public/UnansweredQuestions")


class BM25Retriever:

    def __init__(self) -> None:
        self.sources: list[MinimalSource] = []
        self.bm25: BM25Okapi | None = None

    def tokenize(self, text: str) -> list[str]:
        tokens = text.lower().split()
        return tokens

    def build_index(self, sources: list[MinimalSource]) -> None:
        if not sources:
            raise ValueError("At least one source document is required")
        tokenized_corpus: list[list[str]] = []
        for source in sources:
            src_token: list[str] = self.tokenize(source.content)
            tokenized_corpus.append(src_token)
        if not (any(tokenized_corpus)):
            raise ValueError("The corpus contains no tokens")
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.sources = sources.copy()

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[MinimalSource]:
        if not (any(self.build_index())):
            raise ValueError("BM25 index doesn't exist")
        
        for path in _DATA_QUERY_PATH.glob("*json"):
            with open(path, "r", encoding="utf-8") as ph:
                raw_json = json.load(ph)
                query += raw_json["question"]
                
        if not (any(query)):
            raise ValueError("No question has found")
        tokenized_query = []
        for quer in query:
            tok = quer.lower().split()
            tokenized_query.append(tok)
            
                

