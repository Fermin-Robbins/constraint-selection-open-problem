# Contributing to the Constraint-Selection Open Problem Suite

This repository welcomes contributions that advance our understanding of the constraint-selection framework for emergent search.

## Types of Contributions

### 1. Proof Attempts
Submit proofs (full or partial) for conjectures in `docs/CONJECTURES.md`.

**Format:**
- Use the [Proof Issue Template](.github/ISSUE_TEMPLATE/proof.yml)
- Clearly state the conjecture ID (C1-C5)
- Include assumptions and conditions
- Provide proof sketch with key lemmas
- For full proofs, include a PDF or LaTeX document

### 2. Counterexamples
Disprove conjectures with minimal reproducible examples.

**Format:**
- Use the [Counterexample Issue Template](.github/ISSUE_TEMPLATE/counterexample.yml)
- Provide exact parameters (pi, cost, lambda, etc.)
- Include reproduction code using the `csop` CLI or library
- Explain which condition of the conjecture fails

**Example reproduction:**
```python
from csop.conjectures import probe_monotonicity
import numpy as np

pi = np.array([...])  # Your counterexample
cost = np.array([...])
result = probe_monotonicity(pi, cost)
print(result.violations)  # Shows the violation
```

### 3. Functional Proposals
Propose new selection scores S(o,C) or controller variants.

**Format:**
- Use the [Functional Proposal Template](.github/ISSUE_TEMPLATE/functional.yml)
- Provide mathematical definition with LaTeX
- Explain theoretical motivation
- Include benchmark evidence comparing to existing variants
- Run `csop run-benchmarks` and attach results from `runs/`

### 4. Benchmark Environments
Add new benchmark environments to the suite.

**Requirements:**
- Preserve the minimal mathematical structure
- No network calls or external dependencies
- Include tests in `tests/`
- Update `docs/BENCHMARKS.md` documentation

## Pull Request Process

1. **Fork and branch**: Create a feature branch from `main`
2. **Implement**: Follow existing code style and patterns
3. **Test**: Ensure `pytest -q` passes
4. **Document**: Update relevant docs if needed
5. **PR**: Open a pull request with:
   - Summary of changes
   - Which conjecture/task it addresses
   - Evidence (proof sketch, benchmark artifacts, test results)

## Code Style

- Python 3.10+
- Type hints where practical
- Docstrings for public functions
- Run `ruff check` and `black` before committing

## Running Tests

```bash
pip install -e .[dev]
pytest -v
```

## Running Benchmarks

```bash
csop run-benchmarks --suite toy_mdps
csop plot --latest
```

## Conjecture Probing

```bash
python -c "from csop.conjectures import run_conjecture_suite; run_conjecture_suite()"
```

## Score Variant Comparison

```python
from csop.io import load_run
from csop.scores import run_score_comparison

df, _ = load_run("runs/LATEST_RUN_DIR")
leaderboard, path = run_score_comparison(df)
print(leaderboard)
```

## Repo Structure

```
docs/
  PROBLEM.md          # Formal definitions
  CONJECTURES.md      # What to prove/disprove
  FUNCTIONALS.md      # Canonical forms
  BENCHMARKS.md       # Benchmark specs
src/csop/
  metrics.py          # KL, novelty, selection scores
  policies.py         # Masking operations
  control.py          # Goldilocks controller
  assembly.py         # Assembly proxies A(o)
  repeatability.py    # Repeatability estimators N(o)
  conjectures.py      # Probe and mining tools
  scores.py           # Phi/Psi functional families
  benchmarks.py       # Benchmark runners
  io.py               # I/O and plotting
tests/                # Unit tests
runs/                 # Benchmark outputs (gitignored)
```

## Philosophy

- **Structure-first**: Math definitions come before interpretations
- **Minimal**: Only include what's needed for the problem
- **Reproducible**: All claims must be verifiable via code
- **Collaborative**: Proofs and counterexamples both advance knowledge
