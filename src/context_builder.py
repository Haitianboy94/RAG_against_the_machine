from .models import MinimalSource
from pathlib import Path
from collections.abc import Sequence


class ContextBuilder:
    """Reconstruct and combine retrieved source texts for LLM context.
        Reads original documents using stored character indices and combines
        the extracted text into a formatted context for answer generation.
    """
    def __init__(self) -> None:
        ...

    def read_source(self, source: MinimalSource) -> str:
        """Read a source file and extract text using its character indices.
            Raise an error if the file or indices are invalid.
        """
        file_path: Path = Path(source.file_path)

        if not file_path.is_file():
            raise FileNotFoundError("Source file doesn't exist")

        content = file_path.read_text(encoding="utf-8")

        if not (0 <= source.first_character_index <
                source.last_character_index <= len(content)):
            raise ValueError("Index out of bounds")

        text: str = content[source.first_character_index:
                            source.last_character_index]
        return text

    def build_context(self, sources: Sequence[MinimalSource]) -> str:
        """Extract and combine multiple sources
        into a single formatted string."""
        extracted_text: list[str] = []
        for i, src in enumerate(sources, start=1):
            text = self.read_source(src)
            extracted_text.append(f"Source {i}:\n{text}")
        return "\n\n".join(extracted_text)
