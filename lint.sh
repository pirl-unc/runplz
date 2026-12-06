#!/usr/bin/env bash

set -e

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
  elif [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

PYTHON_EXE="$("${PYTHON}" -c 'import sys; print(sys.executable)')"

SOURCES="runplz tests"

echo "Running ruff check..."
"${PYTHON}" -m ruff check $SOURCES

echo "Running ruff format check..."
"${PYTHON}" -m ruff format --check $SOURCES

echo "Running ty check..."
"${PYTHON}" -m ty check --error-on-warning --python "${PYTHON_EXE}" runplz

echo "All checks passed!"
