import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document
from pathlib import Path
import json
from .models import UnansweredQuestion, AnsweredQuestion


class DocumentsLoader:
    def __init__(self, doc_path: str) -> None:
        """This class is to load a Directory"""
        self.doc_path = doc_path
        if not (os.path.isdir(doc_path)):
            raise FileNotFoundError("This Directory doesn't exist")

    def load_documents(self) -> list[Document]:
        """This methode load a directory and return a langchain Documents
            targetting these files: **/*.py", "**/*.md", "**/*.txt"""
        self.loader = DirectoryLoader(
            path=self.doc_path,
            glob=["**/*.py", "**/*.md", "**/*.txt"],
            loader_cls=TextLoader
        )
        return self.loader.load()

    def get_files(self) -> list[str]:
        """This nethode store and return the files path"""
        file_path = []
        for docs in self.load_documents():
            file_path.append(docs.metadata["source"])
        return file_path


class DataSetLoader:
    """This class loads questiona and parse the .jsons """
    def __init__(self, dataset_path: str | Path) -> None:
        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.is_dir():
            raise FileNotFoundError(f"{self.dataset_path}"
                                    "not exist in your work environment"
                                    )

    def load_dataset(self) -> list[UnansweredQuestion]:
        lst_questions: list[UnansweredQuestion] = []

        for pth in self.dataset_path.glob("*.json"):
            with open(pth, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data["rag_questions"]:
                    lst_questions.append(UnansweredQuestion(
                        question_id=item["question_id"],
                        question=item["question"]
                        )
                    )
        if not any(lst_questions):
            raise ValueError("No questions has been found")
        return lst_questions

    def load_answered_dataset(self) -> list[AnsweredQuestion]:
        """Load and validate answered questions and their reference sources."""
        lst_answer: list[AnsweredQuestion] = []

        for path in self.dataset_path.glob("*.json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data["rag_questions"]:
                    lst_answer.append(AnsweredQuestion.model_validate(item))

        return lst_answer