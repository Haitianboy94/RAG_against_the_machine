.PHONY: install run debug clean lint lint-strict unzip

RAW_DIR := data/raw
ZIP_FILES := $(wildcard $(RAW_DIR)/*.zip)

unzip:
	@set -e; for file in $(ZIP_FILES); do \
		echo "Extracting $$file into $(RAW_DIR)/ ..."; \
		unzip -o "$$file" -d "$(RAW_DIR)"; \
	done
	@echo "All ZIP files extracted successfully!"

install: unzip
	uv sync

run:
	uv run python3 -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache
	rm -rf .venv
	rm -rf data/processed/*
	rm -rf data/output/*
	rm -rf data/raw/vllm-0.10.1

lint:
	flake8 --exclude=.venv .
	python3 -m mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs \
		--explicit-package-bases \
		--exclude '^(venv|\.venv|env)/'

lint-strict:
	flake8 --exclude=.venv .
	python3 -m mypy . \
		--strict \
		--explicit-package-bases \
		--exclude '^(venv|\.venv|env)/'