#!/usr/bin/env bash
# Development mode: backend with auto-reload on :$PORT, Vite dev server on :5173.
# Needs Node/npm. For just using the GUI, run_prod.sh is simpler (no Node required).
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

if ! command -v npm >/dev/null; then
  echo "⚠  npm not found. Install Node.js, or use ./gui/run_prod.sh which serves the pre-built UI."
  exit 1
fi

echo "▶  Starting backend on :$PORT ($PYTHON)"
"$PYTHON" -m uvicorn gui.backend.main:app \
  --host 0.0.0.0 --port "$PORT" --reload \
  --app-dir "$REPO_ROOT" &
BACKEND_PID=$!
trap 'kill $BACKEND_PID 2>/dev/null; exit 0' INT TERM EXIT

if [ ! -d "$SCRIPT_DIR/frontend/node_modules" ]; then
  echo "▶  Installing frontend dependencies…"
  npm install --prefix "$SCRIPT_DIR/frontend"
fi

echo "▶  Starting frontend dev server on :5173"
npm run --prefix "$SCRIPT_DIR/frontend" dev
