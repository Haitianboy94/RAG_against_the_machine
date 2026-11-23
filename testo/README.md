For a real repository, verify that:
1. Every chunk contains at most 2,000 characters.
2. Every chunk has a valid source file path.
3. Every chunk's content matches the original file at its reported character offsets.
4. Both Python and documentation files are processed.
One important limitation: Your current tests use short documents, so they don't fully exercise splitting large files or overlapping chunks.

Once the real-file test passes, your next major component is the retrieval/indexing system, starting with TF-IDF or BM25.

You're progressing through the RAG pipeline in the right order.