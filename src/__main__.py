from pathlib import Path
from .document_loader import DocumentsLoader, DataSetLoader
from .chunker import DocumentChunker
from .retrieval import BM25Retriever
from .batch_retriever import BatchRetriever
from .evaluator import RetrievalEvaluator


def main() -> None:
    vllmpath = Path("data/raw/vllm-0.10.1")
    load_answerQues = Path("datasets_public/public/AnsweredQuestions")
    loader = DocumentsLoader(
        vllmpath
    )
    evaluator = RetrievalEvaluator()
    load_document = loader.load_documents()
    chunks = DocumentChunker()
    chunk = chunks.split_docs(load_document)
    bm25 = BM25Retriever()
    bm25.build_index(chunk)
    dataloader = DataSetLoader(load_answerQues)
    retrieve_question = BatchRetriever(bm25)
    docs_questions = dataloader.load_answered_dataset("dataset_docs_public.json")
    python_code = dataloader.load_answered_dataset("dataset_code_public.json")
    results_docs = retrieve_question.retrieve_all(docs_questions)
    results_code = retrieve_question.retrieve_all(python_code)
    doc_recall = evaluator.evaluate(docs_questions, results_docs)
    code_recall = evaluator.evaluate(python_code, results_code)
    print(f"Documents recall = {doc_recall:.2f}")
    print(f"Python code recall = {code_recall:.2f}")
    
    
if __name__ == "__main__":
    main()
