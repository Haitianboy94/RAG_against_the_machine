from .models import (StudentSearchResults,
                     StudentSearchResultsAndAnswer
                     )
from pathlib import Path


class ResultsStorage:
    """Manage JSON storage for search results and answers."""

    def save_search_results(
        self,
        results: StudentSearchResults,
        file_path: str | Path
    ) -> Path:
        """Save search results to a JSON file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        json_data = results.model_dump_json(indent=4)
        path.write_text(json_data, encoding="utf-8")
        return path

    def load_search_results(
        self,
        file_path: str | Path
    ) -> StudentSearchResults:
        """Load and validate search results from a JSON file."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError("File path doesn't exist")

        json_content = path.read_text(encoding='utf-8')
        result = StudentSearchResults.model_validate_json(json_content)
        return result

    def save_answers(
        self,
        results: StudentSearchResultsAndAnswer,
        file_path: str | Path
    ) -> Path:
        """Save generated answers to a JSON file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        answer = results.model_dump_json(indent=4)
        path.write_text(answer, encoding='utf-8')
        return path

    def load_answers(
        self,
        file_path: str | Path
    ) -> StudentSearchResultsAndAnswer:
        """Load and validate generated answers from a JSON file."""

        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError("This file path doesn't exist")

        answer_content = path.read_text(encoding='utf-8')
        result = StudentSearchResultsAndAnswer.model_validate_json(
            answer_content
            )

        return result
