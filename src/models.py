from pydantic import BaseModel, Field, model_validator
from typing import List, Self
import uuid
from pathlib import Path


class MinimalSource(BaseModel):
    """Basemodel clase to validate data, contain chunks of informations"""
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)
    file_path: str | Path = Field(min_length=1)

    @model_validator(mode="after")
    def last_after_first(self) -> Self:
        if self.last_character_index <= self.first_character_index:
            raise ValueError("last must be after first")
        return self


class Chunk(MinimalSource):
    """Represent a document chunk with its original content."""
    content: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def content_len(self) -> Self:
        if (len(self.content) !=
                self.last_character_index - self.first_character_index):
            raise ValueError("Content length doesn't match")
        return self


class UnansweredQuestion(BaseModel):
    """represent an unanswered question"""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """represent an answered question"""
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """The RagDataset model represents a dataset of RAG questions"""
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The MinimalSearchResults models represent the search results"""
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The MinimalAnswer models represent an answer"""
    answer: str


class StudentSearchResults(BaseModel):
    """The StudentSearchResults models represent search results"""
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """The StudentSearchResultsAndAnswer models
    represent search results with answers"""
    search_results: List[MinimalAnswer]
    k: int
