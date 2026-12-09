from .document_loader import DocumentsLoader, DataSetLoader
from .batch_answer_generator import BatchAnswerGenerator
from .answer_generator import AnswerGenerator
from .batch_retriever import BatchRetriever
from .context_builder import ContextBuilder
from .results_storage import ResultsStorage
from .evaluator import RetrievalEvaluator
from .prompt_builder import PromptBuilder
from .token_manager import TokenManager
from .index_storage import IndexStorage
from .rag_pipeline import RAGPipeline
from .chunker import DocumentChunker
from .retrieval import BM25Retriever
from .models import MinimalSource
from pydantic import TypeAdapter
from pathlib import Path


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
            raise ValueError("Query cannot be empty")
        if k < 0:
            raise ValueError("K cannot be less than 0")
        if k == 0:
            print("[]")
            return

        storage = IndexStorage(index_directory)
        retriever = storage.load_index()
        sources: list[MinimalSource] = list(retriever.search(query, k))
        adapter = TypeAdapter(list[MinimalSource])
        json_data = adapter.dump_json(sources, indent=4)
        print(json_data.decode("utf-8"))

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        index_directory: str = "data/processed",
        k: int = 5
    ) -> None:
        """Retrieve and save search results for a dataset."""
        if k < 0:
            raise ValueError("K cannot be negative")

        path = Path(dataset_path)
        loader = DataSetLoader(path.parent)
        questions = loader.load_dataset(path.name)
        storage = IndexStorage(index_directory)
        retriever = storage.load_index()

        batch_retriever = BatchRetriever(retriever)
        results = batch_retriever.retrieve_all(questions, k)

        output_path = Path(save_directory) / path.name
        result_storage = ResultsStorage()
        saved_result = result_storage.save_search_results(results, output_path)

        print(
              f"\033[92mCompleted successfully! "
              f"Search results saved to {saved_result}\033[0m"
             )

    def answer(
        self,
        query: str,
        index_directory: str = "data/processed",
        k: int = 5
    ) -> None:
        """Generate a grounded answer to a single question."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if k < 0:
            raise ValueError("K cannot be negative")

        if k == 0:
            print("No relevant information was found.")
            return

        storage = IndexStorage(index_directory)
        retriever = storage.load_index()
        token_manager = TokenManager()
        context_builder = ContextBuilder()
        prompt_builder = PromptBuilder(token_manager, 2000)
        answer_generator = AnswerGenerator(token_manager, 256)

        rag_pipeline = RAGPipeline(
            retriever,
            context_builder,
            prompt_builder,
            answer_generator
        )

        answer = rag_pipeline.answer(query, k)
        print(f"\033[92mAnswer generated\033[0m: {answer}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> None:
        """Generate and save answers from existing search results."""
        result_storage = ResultsStorage()
        search_result = result_storage.load_search_results(
                    student_search_results_path
                    )

        context_builder = ContextBuilder()
        token_manager = TokenManager()
        prompt_builder = PromptBuilder(token_manager, 2000)
        answer_generator = AnswerGenerator(token_manager, 256)
        batch_generator = BatchAnswerGenerator(
            context_builder,
            prompt_builder,
            answer_generator
        )

        answers = batch_generator.generate_all(search_result)

        path = Path(student_search_results_path)
        output_path = Path(save_directory) / path.name

        result_storage.save_answers(
            answers,
            output_path
            )

        print(f"\033[92mResult successfully saved in\033[0m: {output_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        """Evaluate retrieval results against reference sources."""
        storage = ResultsStorage()
        search_result = storage.load_search_results(
            student_search_results_path
            )

        path = Path(dataset_path)
        data_loader = DataSetLoader(path.parent)
        reference_questions = data_loader.load_answered_dataset(path.name)
        evaluator = RetrievalEvaluator()
        average_recall = evaluator.evaluate(reference_questions,
                                            search_result
                                            )

        print(f"\033[92mRecall@{search_result.k}:\033[0m {average_recall:4f}")
