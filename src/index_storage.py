from .retrieval import BM25Retriever
from pathlib import Path
import pickle


class IndexStorage:
    """Save and load the .pkl file"""
    def __init__(
        self, index_dir: str | Path = "data/processed"
    ) -> None:
        self.path_dir = Path(index_dir)
        self.path_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.path_dir / "bm25_index.pkl"

    def save_index(self, retriever: BM25Retriever) -> Path:
        """Save the index in a .pkl file"""
        if retriever.bm25 is None:
            raise ValueError("Index hasn't been built")
        with open(self.index_path, "wb") as f:
            pickle.dump(retriever, f)
        return self.index_path

    def load_index(self) -> BM25Retriever:
        """Load the index"""
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        with open(self.index_path, "rb") as f:
            restored_obj = pickle.load(f)
            if not (isinstance(restored_obj,
                    BM25Retriever) and restored_obj.bm25 is not None):
                raise ValueError("Error restoring the object")
        return restored_obj

    def index_exists(self) -> bool:
        """Check if it exist"""
        return self.index_path.is_file()
