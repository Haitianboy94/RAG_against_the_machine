from .models import Chunk
from rank_bm25 import BM25Okapi
import re


class BM25Retriever:
    """Index and retrieve relevant document chunks using the BM25
    ranking algorithm.

    The retriever tokenizes document content, builds a searchable
    index, and ranks chunks according to their relevance to a query.
    """
    def __init__(self) -> None:
        self.sources: list[Chunk] = []
        self.bm25: BM25Okapi | None = None

    def tokenize(self, text: str) -> list[str]:
        """Tokenize words and preserve technical identifiers."""
        identifiers = re.findall(
            r"[a-zA-Z0-9]+(?:[_-][a-zA-Z0-9]+)+",
            text
        )

        camel_identifiers = re.findall(
            r"\b[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*\b",
            text
        )

        acronym_separate = re.sub(
            r"([A-Z])([A-Z])([a-z])",
            r"\1 \2\3",
            text
        )

        apply_camel = re.sub(
            r"([a-z])([A-Z])",
            r"\1 \2",
            acronym_separate
        )

        tokens = re.findall(r"[a-z0-9]+", apply_camel.lower())

        tokens.extend(word.lower() for word in identifiers)
        tokens.extend(word.lower() for word in camel_identifiers)

        stop_words = {
            "what", "which", "how", "why", "where", "when",
            "is", "are", "was", "were", "the", "a", "an",
            "does", "do", "did", "of", "to", "in", "for"
        }

        tokens = [word for word in tokens if word not in stop_words]

        return tokens

    def build_index(self, sources: list[Chunk]) -> None:
        """Build the index"""
        if not sources:
            raise ValueError("At least one source document is required")
        tokenized_corpus: list[list[str]] = []
        for source in sources:
            src_token: list[str] = self.tokenize(
                    f"{source.file_path}\n{source.content}"
                )

            tokenized_corpus.append(src_token)
        if not (any(tokenized_corpus)):
            raise ValueError("The corpus contains no tokens")
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.sources = sources.copy()

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[Chunk]:
        """Search relevant"""
        result: list[Chunk] = []

        if self.bm25 is None:
            raise ValueError("BM25 index has not been built")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 0:
            raise ValueError("Top_k cannot be negative")
        if top_k == 0:
            return []

        tokenized_query = self.tokenize(query)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = scores.argsort()[::-1][:top_k]
        for index in ranked_indices:
            if scores[index] > 0:
                result.append(self.sources[index])
        return result
