from .models import MinimalSource
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """A small search engine, """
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

        result: list[MinimalSource] = []

        if self.bm25 is None:
            raise ValueError("BM25 index has not been built")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("The top_k have to be greater then 0")

        tokenized_query = self.tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = scores.argsort()[::-1][:top_k]
        for index in ranked_indices:
            result.append(self.sources[index])
        return result
