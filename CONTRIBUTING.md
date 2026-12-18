# Contributing to `llm-failover-router`

Contributions, new provider adapters, and bug reports are welcome!

## Development Setup

```bash
git clone https://github.com/m0shaban/llm-failover-router.git
cd llm-failover-router
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Verification Before Opening a PR

```bash
pytest -v
ruff check src tests examples benchmarks
mypy src
python examples/quickstart_router.py
python benchmarks/run_benchmark.py
```
