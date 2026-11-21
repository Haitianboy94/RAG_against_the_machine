from pydantic import BaseModel, Field, model_validator
from typing import List, Self
import uuid


class MinimalSource(BaseModel):
    """Basemodel clase to validate data"""
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)
    file_path: str = Field(min_length=1)
    content: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def last_after_first(self) -> Self:
        if self.last_character_index <= self.first_character_index:
            raise ValueError("last must be after first")
        return self

    @model_validator(mode="after")
    def content_len(self) -> Self:
        if len(self.content) != self.last_character_index - self.first_character_index:
            raise ValueError("Content length doesn't match")
        return self


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int
