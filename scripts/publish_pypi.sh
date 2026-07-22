#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
REPOSITORY="${1:-pypi}"
BUMP_PART="${2:-patch}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python interpreter not found: $PYTHON_BIN" >&2
  echo "Create the environment first, for example: python3 -m venv .venv && .venv/bin/python -m pip install -e '.[dev]'" >&2
  exit 1
fi

case "$REPOSITORY" in
  pypi)
    TWINE_REPOSITORY_ARGS=()
    ;;
  testpypi)
    TWINE_REPOSITORY_ARGS=(--repository testpypi)
    ;;
  *)
    echo "Usage: scripts/publish_pypi.sh [pypi|testpypi] [patch|minor|major|none]" >&2
    exit 1
    ;;
esac

case "$BUMP_PART" in
  patch|minor|major|none)
    ;;
  *)
    echo "Usage: scripts/publish_pypi.sh [pypi|testpypi] [patch|minor|major|none]" >&2
    exit 1
    ;;
esac

cd "$ROOT_DIR"

echo "Publishing hdr-clustering to $REPOSITORY"
echo "Using Python: $PYTHON_BIN"
echo "Version bump: $BUMP_PART"
echo

read -r -s -p "PyPI API token: " PYPI_TOKEN
echo

if [[ -z "$PYPI_TOKEN" ]]; then
  echo "Empty token; aborting." >&2
  exit 1
fi

NEW_VERSION="$("$PYTHON_BIN" scripts/bump_version.py "$BUMP_PART")"
echo "Package version: $NEW_VERSION"

rm -rf dist
"$PYTHON_BIN" -m build --no-isolation
"$PYTHON_BIN" -m twine check dist/*

TWINE_USERNAME="__token__" \
TWINE_PASSWORD="$PYPI_TOKEN" \
"$PYTHON_BIN" -m twine upload "${TWINE_REPOSITORY_ARGS[@]}" dist/*

echo
echo "Upload finished."
