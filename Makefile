.PHONY: install run debug clean lint lint-strict unzip

RAW_DIR := data/raw
ZIP_FILES := $(wildcard $(RAW_DIR)/*.zip)

unzip:
	@set -e; for file in $(ZIP_FILES); do \
		echo "Extracting $$file into $(RAW_DIR)/ ..."; \
		unzip -o "$$file" -d "$(RAW_DIR)"; \
	done
	@echo "All ZIP files extracted successfully!"

install:
	uv sync

run:
	uv run python -m src $(ARGS)

index:
	uv run python -m src index --max_chunk_size 2000

exams:
	exams/scripts/exam_retrieval.sh \
    --student-path . \
    --moulinette-path ./moulinette-ubuntu

edgecases:
	bash exams/scripts/exam_edge_cases.sh --student-path .

answerexam:
	bash exams/scripts/exam_answer.sh \
    --student-path . \
    --moulinette-path ./moulinette-ubuntu

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find src -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache
	rm -rf .pytest_cache

lint:
	flake8 --exclude=.venv,vllm-0.10.1,data,datasets_public .
	python3 -m mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs \
		--explicit-package-bases \
		--exclude '^(venv|\.venv|env|vllm-0\.10\.1|data|datasets_public)/'

lint-strict:
	flake8 --exclude=.venv .
	python3 -m mypy . \
		--strict \
		--explicit-package-bases \
		--exclude '^(venv|\.venv|env|vllm-0\.10\.1|data|datasets_public)/'