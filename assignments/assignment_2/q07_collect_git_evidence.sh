#!/usr/bin/env bash
# Read-only evidence collection. Real reviews and hosted CI must be supplied by the team.
set -euo pipefail
output=${1:-assignments/assignment_2/evidence/git_history.txt}
mkdir -p "$(dirname "$output")"
{
  git remote -v
  git status --short
  git log --graph --oneline --all --max-count=15
} > "$output"
cat "$output"
