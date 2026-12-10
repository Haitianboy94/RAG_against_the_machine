*This project has been created as part of the 42 curriculum by rulouis.*

# RAG against the machine

## Description

RAG against the machine is a Retrieval-Augmented Generation (RAG) system developed in Python as part of the 42 curriculum.

The objective of this project is to build a system capable of retrieving relevant information from a collection of technical documents and source code and generating natural-language answers based on that information.

Instead of relying exclusively on the knowledge of a Large Language Model (LLM), the system retrieves relevant document fragments and provides them to the model as context. This approach improves the reliability of generated answers and reduces hallucinations.

The project uses the vLLM codebase and its documentation as a knowledge base.

### Main features

- Automatic document loading and processing.
- Separate chunking strategies for Python source code and text documents.
- BM25 lexical retrieval.
- Persistent index storage.
- Context construction and token-budget management.
- Grounded answer generation using Qwen3.
- Batch question processing.
- Retrieval evaluation using Recall@k.
- Structured JSON input and output.
- Command-line interface using Python Fire.
- Data validation using Pydantic.
- Graceful error handling.

## Instructions

### Prerequisites

Before running the project, make sure the following tools are available:

- Python 3.10 or later, compatible with the project's dependency configuration.
- uv package manager.
- GNU Make.
- Unzip.
- Sufficient disk space for the dependencies, datasets and model weights.
- An internet connection for the initial dependency installation and model download.

A GPU is not required. However, answer generation may be significantly slower on a CPU.

### Installation

Clone the project repository and navigate to its root directory.

Install the dependencies:

```bash
make install
```

Alternatively:

```bash
uv sync
```

The project uses `uv` for dependency management and reproducible Python environments.

### Environment configuration

If you want to use an other model, create a `.env` file in the root directory of the project.

```bash
touch .env
```

Add the following environment variable:

```env
MODEL_NAME= 'The model name'
```

The `TokenManager` reads the `MODEL_NAME` environment variable to determine which tokenizer and language model should be loaded.

The model name must correspond to a valid and compatible Hugging Face model.

The default model required by the project is:

```text
Qwen/Qwen3-0.6B
```

The tokenizer and model weights are downloaded automatically during their first initialization if they are not already cached locally.

The `.env` file should not be committed to the Git repository.

### Dataset preparation

Place the documents and source code archives inside:

```text
data/raw/
```

Extract the ZIP archives using:

```bash
make unzip
```

Alternatively, place the extracted documents directly inside the `data/raw/` directory.

Place the evaluation datasets inside their corresponding directories:

```text
data/datasets/AnsweredQuestions/
data/datasets/UnansweredQuestions/
```

### Project structure

The expected project organization is:

```text
.
├── src/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── datasets/
│   │   ├── AnsweredQuestions/
│   │   └── UnansweredQuestions/
│   └── output/
│       ├── search_results/
│       └── search_results_and_answer/
├── .env
├── .gitignore
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

Generated indexes, datasets, model weights, virtual environments and generated outputs should not be committed to the repository.

## System Architecture

The project is organized into independent components, each responsible for a specific stage of the RAG pipeline.

This modular architecture separates document processing, retrieval, answer generation, storage and evaluation.

### Indexing pipeline

```text
Raw Documents
      |
      v
DocumentsLoader
      |
      v
DocumentChunker
      |
      v
BM25Retriever
      |
      v
IndexStorage
      |
      v
Persistent Index
```

### Retrieval and generation pipeline

```text
User Question
      |
      v
BM25Retriever
      |
      v
Top-K Relevant Chunks
      |
      v
ContextBuilder
      |
      v
PromptBuilder <---- TokenManager
      |
      v
AnswerGenerator
      |
      v
Generated Answer
```

### Main components

| Component | Responsibility |
|---|---|
| DocumentsLoader | Loads supported documents from the knowledge base. |
| DataSetLoader | Loads and validates question datasets. |
| DocumentChunker | Divides documents into smaller searchable chunks. |
| BM25Retriever | Indexes chunks and retrieves relevant information. |
| IndexStorage | Saves and loads the persistent retrieval index. |
| BatchRetriever | Processes multiple retrieval queries. |
| ContextBuilder | Builds context from retrieved sources. |
| TokenManager | Manages tokenization and token budgets. |
| PromptBuilder | Constructs grounded prompts within the token budget. |
| AnswerGenerator | Generates answers using the language model. |
| RAGPipeline | Coordinates retrieval and answer generation. |
| BatchAnswerGenerator | Generates answers for multiple questions. |
| ResultsStorage | Saves and loads structured JSON results. |
| RetrievalEvaluator | Calculates retrieval performance using Recall@k. |
| RAGCLI | Exposes the system through a command-line interface. |

## Chunking Strategy

Chunking is an essential stage of a RAG system.

Instead of indexing entire documents, the system divides them into smaller fragments called chunks. This allows the retrieval algorithm to identify more precise and relevant sections of a document.

The maximum supported chunk size is 2,000 characters.

### Markdown and text documents

Markdown and plain-text documents are processed using recursive character-based splitting.

The objective is to preserve meaningful text boundaries whenever possible while respecting the maximum chunk size.

Chunk overlap helps preserve information that might otherwise be lost between two consecutive chunks.

### Python source code

Python source files are processed using a separate code-oriented chunking strategy.

Unlike natural-language documents, Python source code contains structural elements such as functions, classes and methods.

The objective is to preserve meaningful code structures whenever possible while respecting the maximum chunk size.

This makes it easier for the retrieval system to associate technical questions with relevant sections of the implementation.

### Chunk metadata

Each chunk contains the following information:

| Field | Description |
|---|---|
| file_path | Path to the original document. |
| first_character_index | Starting character position. |
| last_character_index | Exclusive ending character position. |
| content | Original text contained in the chunk. |

Character positions allow the system to identify the exact location of retrieved information inside the original document.

Pydantic validators ensure that:

- Character indexes are non-negative.
- The ending index is greater than the starting index.
- Chunk content is not empty.
- Chunk content does not exceed 2,000 characters.
- Content length matches the difference between the character indexes.

Preserving accurate source locations is particularly important during retrieval evaluation.

## Retrieval Method

The project uses BM25, also known as Best Matching 25, as its lexical retrieval algorithm.

BM25 is a ranking algorithm commonly used in information retrieval and search engines.

Unlike semantic retrieval methods based on embeddings, BM25 ranks documents according to the relationship between the words contained in a query and the words contained in indexed documents.

### How BM25 works

BM25 considers three main factors:

- Term frequency: how frequently a query term appears in a document.
- Inverse document frequency: how rare or informative a term is across the document collection.
- Document length normalization: prevents longer documents from receiving unfairly high scores.

The general BM25 scoring formula is:

```text
                        f(q, D) × (k1 + 1)
score(D, Q) = Σ IDF(q) × -----------------------------
                        f(q, D) + k1 × (1 - b + b × |D|/avgdl)
```

Where:

- `D` represents a document or chunk.
- `Q` represents the user query.
- `q` represents an individual query term.
- `f(q, D)` represents the frequency of the term in the document.
- `IDF(q)` represents the inverse document frequency.
- `|D|` represents the document length.
- `avgdl` represents the average document length.
- `k1` controls term-frequency saturation.
- `b` controls document-length normalization.

### Retrieval process

1. Load the previously generated index.
2. Process and tokenize the user query.
3. Calculate BM25 relevance scores.
4. Rank chunks according to their scores.
5. Filter out irrelevant results.
6. Return up to the requested number of relevant sources.

The system returns an empty result when no relevant information is found.

### Why BM25?

BM25 was selected because it is:

- Lightweight and computationally efficient.
- Suitable for CPU-based environments.
- Effective for technical documentation.
- Particularly useful for matching function names, class names and programming terminology.
- Independent of embedding models and external vector databases.

The main limitation of BM25 is that it relies on lexical similarity. It may struggle with synonyms, paraphrased questions and queries that require semantic understanding.

## Answer Generation

The system uses the Hugging Face Transformers library and the Qwen/Qwen3-0.6B language model.

The generation process consists of several stages.

### Context construction

The retrieved sources are used to reconstruct relevant information from the original documents.

The resulting context is provided to the prompt builder.

### Token management

The language model processes tokens rather than individual characters.

The `TokenManager` is responsible for:

- Loading the tokenizer.
- Counting tokens.
- Truncating text when necessary.
- Preserving the available input-token budget.

The prompt builder first calculates the number of tokens required by the instructions and the question. The remaining token budget is allocated to the retrieved context.

The final prompt is checked again to ensure that it respects the configured input-token limit.

### Prompt construction

The model receives instructions requiring it to answer using the retrieved context rather than inventing information.

The prompt follows this general structure:

```text
Answer the question using only the provided context.
Do not invent information.

Context:
<retrieved information>

Question:
<user question>

Answer:
```

### Model inference

The answer generator applies the model's chat template, tokenizes the prompt and generates an answer.

Deterministic generation is used to reduce unnecessary randomness.

Only newly generated tokens are decoded, preventing the original prompt from appearing in the final answer.

If no relevant sources are retrieved, the system returns:

```text
No relevant information was found.
```

## Example Usage

The project exposes six main commands through Python Fire.

To display the available commands:

```bash
uv run python -m src --help
```

### 1. Index documents

Build the retrieval index from the document collection:

```bash
uv run python -m src index --max_chunk_size 2000
```

The generated index is stored inside `data/processed/` by default.

### 2. Search

Retrieve the five most relevant sources for a question:

```bash
uv run python -m src search "What is PagedAttention?" --k 5
```

The search command returns structured JSON containing source file paths and character ranges.

### 3. Search a dataset

Retrieve relevant sources for all questions contained in a dataset:

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 5 \
    --save_directory data/output/search_results/UnansweredQuestions
```

For the Python source code dataset:

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
    --k 5 \
    --save_directory data/output/search_results/UnansweredQuestions
```

A progress bar displays the processing status.

### 4. Generate an answer

Generate an answer using retrieved information:

```bash
uv run python -m src answer "What is PagedAttention?" --k 5
```

Make sure the `MODEL_NAME` environment variable is configured in the `.env` file before executing this command.

### 5. Generate answers for a dataset

Generate answers using previously saved retrieval results:

```bash
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The language model is initialized once and reused for the questions in the dataset.

The generated JSON preserves the question identifiers, questions and retrieved sources while adding the generated answers.

### 6. Evaluate retrieval performance

Evaluate documentation retrieval:

```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Evaluate Python source code retrieval:

```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

## Performance Analysis

The retrieval system is evaluated using Recall@k.

Recall@k measures the proportion of expected sources successfully retrieved among the top-k search results.

```text
             Number of relevant sources retrieved
Recall@k = ---------------------------------------
             Total number of expected sources
```

A retrieved source is considered a match when:

- Its file path matches the expected source.
- The Intersection over Union (IoU) of their character ranges is at least 0.05.

The final score is calculated by averaging the recall scores across the evaluated questions.

### Official Moulinette results

The retrieval system was evaluated using the official 42 Moulinette and the public evaluation datasets.

| Metric | Documentation | Python source code |
|---|---:|---:|
| Number of questions | 100 | 99 |
| Recall@1 | 57.00% | 25.25% |
| Recall@3 | 74.00% | 49.49% |
| Recall@5 | 83.00% | 57.58% |
| Required Recall@5 | 80.00% | 50.00% |
| Evaluation result | PASS | PASS |

Both datasets exceed the mandatory retrieval thresholds.

The documentation dataset exceeds its required threshold by 3 percentage points, while the Python source code dataset exceeds its required threshold by approximately 7.58 percentage points.

The locally implemented retrieval evaluator produced scores consistent with the official Moulinette.

### Execution performance

During local development, batch retrieval for the 99 Python source code questions completed in approximately six seconds.

Answer generation is more computationally expensive than lexical retrieval because it requires language model inference.

A local CPU-based test generated answers for three questions in approximately three minutes and twelve seconds, averaging around 64 seconds per question.

These measurements depend on the hardware, document collection, context length and model configuration.

### Limitations

Although the system satisfies the required retrieval thresholds, several limitations remain:

- BM25 does not directly understand semantic relationships between words.
- Questions containing unfamiliar terminology may retrieve fewer relevant sources.
- Relevant information may be distributed across multiple chunks.
- The model's limited reasoning capacity may produce incomplete answers.
- CPU-based answer generation can be slow.
- Retrieval recall does not guarantee that every generated answer is correct.

Potential future improvements include semantic embeddings, hybrid retrieval, reranking and query-result caching.

## Design Decisions

### Modular architecture

Each major responsibility is implemented in a separate class.

This approach improves maintainability, readability and testability while reducing unnecessary dependencies between components.

### Persistent index

The retrieval index is saved locally using Python serialization.

This avoids rebuilding the complete index every time a question is submitted.

For security reasons, serialized indexes should only be loaded from trusted sources.

### Pydantic validation

Pydantic is used to validate the data exchanged between the different pipeline stages.

This helps detect invalid character indexes, malformed datasets, invalid search results and inconsistent chunk metadata.

### Configurable paths

Input datasets, output directories and index locations can be configured through command-line arguments where supported.

This avoids unnecessarily coupling the implementation to a single directory layout.

### Environment variables

The language model name is configured through the `.env` file instead of being hardcoded throughout the application.

This makes model configuration easier while preserving compatibility with the required Qwen3 model.

### Local execution

The project runs locally without requiring a paid language model API or an external vector database.

This reduces external dependencies and allows the system to operate offline once the required dependencies and model weights have been downloaded.

### Error handling

The application validates inputs and handles common exceptions to provide understandable error messages instead of unnecessary tracebacks.

Handled situations include:

- Empty queries.
- Negative values of `k`.
- Zero requested results.
- Missing files and directories.
- Invalid JSON documents.
- Invalid dataset structures.
- Missing required fields.
- Invalid source character ranges.
- Missing or duplicate question identifiers during evaluation.
- Invalid token budgets.

## Challenges Faced

### Preserving character indexes

One of the main challenges was ensuring that each retrieved chunk corresponded to its exact position inside the original document.

Incorrect character indexes can cause a relevant source to be rejected during evaluation.

This was addressed by tracking source positions during chunking and validating the relationship between character ranges and chunk content.

### Improving retrieval quality

Finding relevant information in technical documentation and Python source code requires different considerations.

The retrieval pipeline was progressively refined through repeated testing, query processing adjustments and result filtering.

The improvements allowed both public datasets to exceed the mandatory Recall@5 thresholds.

### Managing token budgets

The retrieved context can contain more information than the configured input-token budget allows.

This was addressed by separating token management from prompt construction and calculating the available context budget before generating the final prompt.

### Handling invalid input

Malformed JSON files, missing fields and incorrect command-line arguments can interrupt the pipeline.

Input validation was added at the appropriate boundaries, with controlled exception handling at the CLI entry point.

A total of 26 robustness test cases were successfully checked during development.

### Static type checking

Some libraries return multiple possible types, while Python's generic collection types introduce additional typing constraints.

These issues were addressed through explicit type annotations, runtime type validation and compatible collection interfaces.

All 18 implementation source files passed Mypy using the mandatory checking flags.

### CPU-based model inference

Generating answers on a CPU is significantly slower than retrieving documents using BM25.

The batch answer generator addresses unnecessary initialization overhead by loading the model once and reusing it for multiple questions.

## Makefile

The project provides a Makefile to simplify common development tasks.

| Command | Description |
|---|---|
| `make install` | Installs project dependencies. |
| `make unzip` | Extracts document archives. |
| `make run` | Executes the CLI. |
| `make debug` | Executes the CLI using Python's debugger. |
| `make clean` | Removes temporary Python caches. |
| `make lint` | Runs Flake8 and mandatory Mypy checks. |
| `make lint-strict` | Runs optional stricter type checking. |

Arguments can be passed through the Makefile:

```bash
make run ARGS="search 'What is PagedAttention?' --k 5"
```

To start the debugger:

```bash
make debug ARGS="search 'What is PagedAttention?' --k 5"
```

### Code quality

Run the mandatory code quality checks:

```bash
make lint
```

The project uses Flake8 for Python coding standards and Mypy for static type checking.

External datasets, third-party source code and virtual environments are excluded from the linting process because they are not part of the project's implementation.

## Resources

### Official documentation

- Python documentation: https://docs.python.org/3/
- Python AST documentation: https://docs.python.org/3/library/ast.html
- Pydantic documentation: https://docs.pydantic.dev/
- LangChain documentation: https://docs.langchain.com/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Qwen3 model: https://huggingface.co/Qwen/Qwen3-0.6B
- PyTorch documentation: https://docs.pytorch.org/
- Python Fire: https://github.com/google/python-fire
- Rank BM25: https://github.com/dorianbrown/rank_bm25
- uv documentation: https://docs.astral.sh/uv/
- tqdm documentation: https://tqdm.github.io/
- Mypy documentation: https://mypy.readthedocs.io/
- Flake8 documentation: https://flake8.pycqa.org/
- vLLM documentation: https://docs.vllm.ai/

### Academic references

- Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
- Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
- Manning, Raghavan and Schütze (2008). Introduction to Information Retrieval.

### Use of Artificial Intelligence

Artificial intelligence, particularly ChatGPT, was used as a learning and development assistant throughout this project.

AI assistance was used for:

- Understanding Retrieval-Augmented Generation concepts.
- Learning how BM25, tokenization and language model inference work.
- Discussing software architecture and class responsibilities.
- Suggesting class and method signatures.
- Reviewing implementation attempts.
- Understanding Python, Pydantic and library-specific behavior.
- Debugging errors and resolving static typing issues.
- Preparing test cases and validating edge cases.
- Understanding retrieval evaluation and Moulinette results.
- Reviewing the Makefile.
- Preparing and organizing project documentation.

The core implementation was developed progressively by the author, with AI providing explanations, guidance, code review and targeted correction suggestions.

AI was also used to draft this README based on the implemented system and the observed development and evaluation results.

The author remains responsible for understanding, reviewing, testing and explaining the submitted implementation.

## Conclusion

This project provided practical experience in building a complete Retrieval-Augmented Generation system, from document ingestion and indexing to retrieval, language model inference and evaluation.

It also strengthened knowledge of Python programming, object-oriented design, information retrieval, data validation, prompt construction, token management and software testing.

The system successfully exceeds the mandatory retrieval performance thresholds on both public evaluation datasets and provides a modular foundation for future improvements.