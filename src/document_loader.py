import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document
from pathlib import Path
import json
from .models import UnansweredQuestion, AnsweredQuestion


class DocumentsLoader:
    def __init__(self, doc_path: str | Path) -> None:
        """This class is to load a Directory"""
        self.doc_path = doc_path
        if not (os.path.isdir(doc_path)):
            raise FileNotFoundError("This Directory doesn't exist")

    def load_documents(self) -> list[Document]:
        """This methode load a directory and return a langchain Documents
            targetting these files: **/*.py", "**/*.md", "**/*.txt"""
        self.loader = DirectoryLoader(
            path=str(self.doc_path),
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

    def load_dataset(self, filename: str | None = None
                     ) -> list[UnansweredQuestion]:
        """Load questions from a specific JSON file or all dataset files."""
        paths: list[Path] = []
        lst_questions: list[UnansweredQuestion] = []

        if filename is None:
            paths = list(self.dataset_path.glob("*.json"))
        else:
            path = self.dataset_path / filename

            if not path.is_file():
                raise FileNotFoundError(f"Dataset file not found: {path}")

            paths.append(path)

        for pth in paths:
            with open(pth, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("Pass a valid dictionary to continue")

                if "rag_questions" not in data:
                    raise ValueError("Missing rag_questions key")

                if not isinstance(data["rag_questions"], list):
                    raise ValueError("Rag questions must be a list")

                for item in data["rag_questions"]:
                    lst_questions.append(
                        UnansweredQuestion.model_validate(item)
                        )

        if not lst_questions:
            raise ValueError("No questions found")

        return lst_questions

    def load_answered_dataset(self,
                              filename: str | None = None
                              ) -> list[AnsweredQuestion]:

        """Load and validate answered questions and their reference sources."""
        paths: list[Path] = []
        lst_answer: list[AnsweredQuestion] = []
        if filename is None:
            paths = list(self.dataset_path.glob("*.json"))

        else:
            pathh = self.dataset_path / filename
            if not pathh.is_file():
                raise FileNotFoundError(f"Dataset file not found: {pathh}")
            paths.append(pathh)

        for path in paths:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("Pass a valide dictionary to continue")

                if "rag_questions" not in data:
                    raise ValueError("Missing rag_questions key")

                if not isinstance(data["rag_questions"], list):
                    raise ValueError("Rag questions must be a list")

                for item in data["rag_questions"]:
                    lst_answer.append(AnsweredQuestion.model_validate(item))

        if not lst_answer:
            raise ValueError("No answer found")

        return lst_answer
