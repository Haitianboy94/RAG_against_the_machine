from batch_retriever import BatchRetriever
from .models import StudentSearchResults
from pathlib import Path
_OUTPUT_DIRECTORY = "data/output"


class ResultsExporter:
    """Export structured retrieval and answer results to JSON files."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = output_dir
        output_dir = Path(_OUTPUT_DIRECTORY)
        output_dir.mkdir(parents=True, exist_ok=True)

    def export_search_results(
        self,
        results: StudentSearchResults,
        filename: str
    ) -> Path:

        