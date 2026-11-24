# from rank_bm25 import BM25Okapi

# documents = [
#     "Python is a programming language",
#     "The KV cache stores attention keys and values",
#     "The scheduler manages GPU memory",
#     "PagedAttention improves memory management"
# ]

# # Step 1: Tokenize documents
# tokenized_documents = []

# for document in documents:
#     tokens = document.lower().split()
#     tokenized_documents.append(tokens)

# # Step 2: Build the index
# bm25 = BM25Okapi(tokenized_documents)

# # Step 3: Prepare the query
# query = "GPU memory"
# tokenized_query = query.lower().split()

# # Step 4: Calculate scores
# scores = bm25.get_scores(tokenized_query)

# # Step 5: Display results
# for document, score in zip(documents, scores):
#     print(f"Score: {score:.4f} | {document}")

from pathlib import Path
import json


DIR_PATH_UNANSWER_QUESTION = Path("datasets_public/public/UnansweredQuestions")
for path in DIR_PATH_UNANSWER_QUESTION.glob("*.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data.get("rag_questions", []):
        print(item["question"])