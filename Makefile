.PHONY: install lint format typecheck test cov check demo serve eval bench plots docker clean

install:  ## Install the package with development and benchmark extras
	pip install -e ".[dev,bench]"

lint:  ## Lint and check formatting
	ruff check .
	ruff format --check .

format:  ## Auto-format and fix lint issues
	ruff format .
	ruff check --fix .

typecheck:  ## Static type-check (mypy --strict)
	mypy

test:  ## Run the test suite
	pytest

cov:  ## Run the tests with a coverage report
	pytest --cov=medina --cov-report=term-missing

check: lint typecheck test  ## Everything CI runs

demo:  ## Index the bundled multilingual sample and start the server
	medina index examples/data/kb.jsonl --db medina-data --collection kb --embedder lsa --lsa-dim 32
	medina serve --db medina-data

serve:  ## Start the API and web UI on http://127.0.0.1:8000
	medina serve --db medina-data

eval:  ## Evaluate on BEIR SciFact (downloads it on first run)
	medina eval scifact --embedder lsa --output benchmarks/results/beir_scifact.json

bench:  ## ANN benchmark: HNSW vs exact search vs FAISS
	python benchmarks/ann_benchmark.py --n 20000 --dim 128 --faiss --out benchmarks/results/ann_synthetic_20k.json
	python benchmarks/scaling_benchmark.py --out benchmarks/results/scaling.json

plots:  ## Regenerate the charts in docs/assets from benchmark results
	python benchmarks/plot.py

docker:  ## Build the container image
	docker build -t medina:latest .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .hypothesis .coverage htmlcov dist build
