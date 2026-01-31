#!/usr/bin/env bash
set -euo pipefail

# Bulk create GitHub issues from plan/github_issues.yaml using the GitHub CLI (`gh`)
#
# Usage:
#   ./scripts/bulk_create_issues.sh OWNER/REPO
#
# Prereqs:
#   - Install GitHub CLI: https://cli.github.com/
#   - Authenticate: gh auth login
#   - You have permission to create labels/issues in the repo.

REPO="${1:-}"
if [[ -z "${REPO}" ]]; then
  echo "Usage: $0 OWNER/REPO"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLAN_FILE="${ROOT_DIR}/plan/github_issues.yaml"

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: gh not found. Install GitHub CLI first."
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  echo "Error: python not found."
  exit 1
fi

python "${ROOT_DIR}/scripts/bulk_create_issues.py" "${REPO}" "${PLAN_FILE}"
