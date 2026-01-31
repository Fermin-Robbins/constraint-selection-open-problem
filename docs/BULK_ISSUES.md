# Bulk GitHub Issue Creation

This repo includes a bulk-issue plan and scripts that use the GitHub CLI (`gh`)
to create **labels** and **issues** in one shot.

## Files
- `plan/github_issues.yaml` – source of truth (labels + issues)
- `plan/github_issues.csv` – same issues in CSV form (optional)
- `scripts/bulk_create_issues.sh` – convenience wrapper
- `scripts/bulk_create_issues.py` – implementation

## Prereqs
1) Install GitHub CLI (`gh`)
2) Authenticate: `gh auth login`
3) Create a GitHub repo and push this project scaffold

## Run
```bash
./scripts/bulk_create_issues.sh OWNER/REPO
```

## What it does
- Creates/updates the labels defined in `plan/github_issues.yaml`
- Creates one issue per task from `plan/tasks.yaml` (embedded in the YAML)

Tip: If you prefer milestones, add them to the YAML and extend the script.
