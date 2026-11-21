.PHONY: install run debug clean lint lint-strict unzip

ZIP_FILES := $(wildcard *.zip)

unzip:
	@set -e; for file in $(ZIP_FILES); do \
		name=$$(basename "$$file" .zip); \
		echo "Extracting $$file into $$name/ ..."; \
		mkdir -p "$$name"; \
		unzip -o "$$file" -d "$$name"; \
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