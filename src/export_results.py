from .models import StudentSearchResults
from pathlib import Path
_OUTPUT_DIRECTORY = "data/output"


class ResultsExporter:
    """Export structured retrieval and answer results to JSON files."""
    def __init__(self, output_dir: str | Path = _OUTPUT_DIRECTORY) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_search_results(
        self,
        results: StudentSearchResults,
        filename: str
    ) -> Path:
        """Serialize search results to a JSON file and return its path."""
        file_path = self.output_dir/filename
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(results.model_dump_json(indent=4))
        return file_path

