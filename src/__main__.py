# from pathlib import Path
# from .document_loader import DocumentsLoader, DataSetLoader
# from .chunker import DocumentChunker
# from .retrieval import BM25Retriever
# from .batch_retriever import BatchRetriever
# from .evaluator import RetrievalEvaluator
# from .index_storage import IndexStorage
# from time import perf_counter


# def main() -> None:
#     vllmpath = Path("data/raw/vllm-0.10.1")
#     load_answerQues = Path("datasets_public/public/AnsweredQuestions")
#     storage = IndexStorage()
#     evaluator = RetrievalEvaluator()
#     start = perf_counter()
#     if storage.index_exists():
#         bm25 = storage.load_index()
#         print("Index loaded successfully")
#     else:
#         bm25 = BM25Retriever()
#         chunks = DocumentChunker()

#         loader = DocumentsLoader(
#             vllmpath
#         )
#         load_document = loader.load_documents()
#         chunk = chunks.split_docs(load_document)
#         bm25.build_index(chunk)
#         saved_index = storage.save_index(bm25)
#         print(f"Index saved to: {saved_index}")
#     end = perf_counter()
#     print(f"Execution time: {end - start:.2f} seconds")

#     dataloader = DataSetLoader(load_answerQues)
#     retrieve_question = BatchRetriever(bm25)
#     docs_questions = dataloader.load_answered_dataset("dataset_docs_public.json")
#     python_code = dataloader.load_answered_dataset("dataset_code_public.json")
#     results_docs = retrieve_question.retrieve_all(docs_questions)
#     results_code = retrieve_question.retrieve_all(python_code)
#     doc_recall = evaluator.evaluate(docs_questions, results_docs)
#     code_recall = evaluator.evaluate(python_code, results_code)
#     print(f"Documents recall = {doc_recall:.2f}")
#     print(f"Python code recall = {code_recall:.2f}")


# if __name__ == "__main__":
#     main()

import fire
from .cli import RAGCLI
import sys


def main() -> None:
    try:
        fire.Fire(RAGCLI)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
