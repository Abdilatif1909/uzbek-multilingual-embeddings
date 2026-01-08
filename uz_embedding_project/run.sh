#!/usr/bin/env bash
set -e

# Activate virtualenv if present
if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$(pwd)"
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
