#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
branch=$(git branch --show-current)
case "$branch" in
  feat/*|fix/*|chore/*) ;;
  *) echo 'Promotion requires a feat/, fix/ or chore/ branch' >&2; exit 1 ;;
esac
if [ -n "$(git status --porcelain)" ]; then
  echo 'Commit or remove working tree changes before promotion' >&2
  exit 1
fi
make check
git switch main
git merge --ff-only "$branch"
