# Constraint–Selection Open Problem Suite

A structure-first, math-first open problem + benchmark repository for the **Constraint–Selection** family of functionals:
- Constrained policy via multiplicative masks
- Novelty as KL tail-shift
- Selection-intensity score family using assembly depth + repeatability
- A novelty controller (Goldilocks constraint governor)
- A minimal benchmark harness to test emergence vs pathology

This repo provides:
- A formal problem statement (no metaphysics required)
- Conjectures and counterexample targets
- A reference implementation with 120+ tests
- Tools for probing conjectures and mining counterexamples
- A task/dependency plan in YAML for agentic execution

## Quick Start

```bash
# Install
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

# Run benchmarks
csop run-benchmarks --suite toy_mdps
csop plot --latest

# Probe conjectures
python -c "from csop.conjectures import run_conjecture_suite; run_conjecture_suite()"

# Run tests
pytest -v
```

## Repo map
- `docs/PROBLEM.md` – Definitions + formal setup
- `docs/CONJECTURES.md` – What to prove/disprove/improve
- `docs/FUNCTIONALS.md` – Canonical functionals & recommended variants
- `docs/BENCHMARKS.md` – Benchmark definitions + metrics
- `docs/AGENTIC_EXECUTION.md` – How to drive this repo with coding agents
- `plan/tasks.yaml` – Full task graph (dependencies + acceptance tests)
- `src/csop/` – Package target (reference implementation)
- `tests/` – Unit tests (math sanity + reproducibility)
- `notebooks/` – Optional explorations (kept minimal)

## Contributing

We welcome:
- **Proof attempts** for conjectures C1-C5
- **Counterexamples** with reproducible code
- **New functionals** S(o,C) with benchmark evidence
- **Benchmark environments** that preserve the mathematical structure

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed submission guidelines.

### Quick contribution examples

**Probe a conjecture:**
```python
from csop.conjectures import run_conjecture_suite
run_conjecture_suite()  # Runs C2/C3 probes, saves to runs/
```

**Compare score variants:**
```python
from csop.scores import run_score_comparison
from csop.io import load_run

df, _ = load_run("runs/YOUR_RUN")
leaderboard, _ = run_score_comparison(df)
print(leaderboard)
```

**Submit via issue templates:**
- [Proof attempt](.github/ISSUE_TEMPLATE/proof.yml)
- [Counterexample](.github/ISSUE_TEMPLATE/counterexample.yml)
- [Functional proposal](.github/ISSUE_TEMPLATE/functional.yml)

## License
MIT (set in `LICENSE`).

## Bulk issue creation
See `docs/BULK_ISSUES.md` and run `./scripts/bulk_create_issues.sh OWNER/REPO`.
