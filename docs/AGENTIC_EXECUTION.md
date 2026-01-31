# Agentic Execution Guide

This repo is intended for autonomous coding agents. Use `plan/tasks.yaml` as the source of truth.

## Workflow
1) Create the repo and commit the scaffold.
2) Implement tasks in topological order of dependencies.
3) Each task must include:
   - code changes
   - tests
   - a short PR description or commit message referencing the task id

## Acceptance gates
- All unit tests pass: `pytest -q`
- Formatting/lint (if enabled): `ruff`, `black`
- Benchmark run produces artifacts in `runs/`
- Documentation builds or renders (markdown validated)

## Non-goals
- No network calls in benchmarks
- No reliance on proprietary APIs for the reference harness
