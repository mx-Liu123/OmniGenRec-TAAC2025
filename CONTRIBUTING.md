#+ Contributing

Thanks for your interest in contributing! We aim to keep the codebase stable and reproducible with minimal intrusive changes.

## Principles
- Configuration-first: prefer flags/YAML over hardcoding.
- Minimal diffs: keep PRs focused and avoid large refactors.
- Testability: add or update small tests for core logic changes.
- Reproducibility: include seeds, commands, and before/after logs for perf changes.
- Offline-friendly: avoid mandatory online downloads; provide caching/fallbacks.

See `AGENT.md` for detailed conventions, scope, and roadmap.

## How to contribute
- Open an issue first for significant changes.
- Keep PRs small and well-scoped; include rationale and migration notes if needed.
- Add tests under `tests/` when touching data alignment, losses, or metrics.
- Avoid committing large datasets, secrets, or private paths.

## Development setup
- Python 3.10+, PyTorch 2.2+
- Install: `pip install -r requirements.txt`
- Test: `pytest -q`

## Code of Conduct
By participating, you agree to uphold the standards in `CODE_OF_CONDUCT.md`.
