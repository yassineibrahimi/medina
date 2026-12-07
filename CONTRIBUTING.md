# Contributing

Thanks for taking an interest in Medina. Issues and pull requests are welcome.

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,bench]"
pre-commit install          # optional: run ruff on every commit
```

## Before opening a pull request

```bash
make check                  # ruff, formatting, mypy --strict and the test suite
```

- Add tests with every change. Bug fixes should come with a test that fails without the fix.
- Keep public functions typed and documented; `mypy --strict` must pass.
- If a change affects speed or retrieval quality, re-run the relevant script in `benchmarks/` and include the before and after numbers in the pull request.
- Keep the core dependency-light: anything heavy (models, GPU libraries) belongs behind an optional extra.

## Reporting a bug

Include the Medina and Python versions, the smallest input that shows the problem, what you expected, and what happened instead.
