from .document_loader import DocumentsLoader
from .chunker import DocumentChunker
from .retrieval import BM25Retriever
from .index_storage import IndexStorage
from pydantic import TypeAdapter
from .models import MinimalSource


class RAGCLI:
    """Expose RAG operations through a command-line interface."""

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_directory: str = "data/raw",
        index_directory: str = "data/processed"
    ) -> None:
        """Build and persist a searchable index from raw documents."""
        if not 0 < max_chunk_size <= 2000:
            raise ValueError("Chunk size must be between 1 and 2000")

        chunk_overlap = min(50, max_chunk_size // 10)

        loader = DocumentsLoader(raw_directory)
        documents = loader.load_documents()
        chunker = DocumentChunker(chunk_size=max_chunk_size,
                                  chunk_overlap=chunk_overlap
                                  )

        chunks = chunker.split_docs(documents)
        bm25 = BM25Retriever()
        bm25.build_index(chunks)
        saved_index = IndexStorage(index_directory)
        saved_index.save_index(bm25)

        print(
            f"\033[92mIngestion complete! "
            f"Indices saved under {index_directory}\033[0m"
        )

    def search(
        self,
        query: str,
        k: int = 5,
        index_directory: str = "data/processed"
    ) -> None:
        """Retrieve and display the top-k relevant sources."""
        if not query.strip():
            raise ValueError("Query connot be empty")
        if k < 0:
            raise ValueError("K cannot be less than 0")
        if k == 0:
            print("[]")
            return
        
        storage = IndexStorage(index_directory)
        retriever = storage.load_index()
        search_for = retriever.search(query, k)
        adapter = TypeAdapter(list[MinimalSource])
        json_data = adapter.dump_json(search_for, indent=4)
        print(json_data.decode("utf-8"))
        
        

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 5
    ) -> None:
        ...

    def answer(
        self,
        query: str,
        k: int = 5
    ) -> None:
        ...

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        ...

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        ...