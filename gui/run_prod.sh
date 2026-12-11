#!/usr/bin/env bash
# Serve the GUI (API + pre-built UI) from one port: http://localhost:$PORT
# The built UI is committed in gui/frontend/dist, so Node is not needed.
# Pass --build to rebuild the UI first (needs npm).
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

if [ "${1:-}" = "--build" ] || [ ! -f "$SCRIPT_DIR/frontend/dist/index.html" ]; then
  if ! command -v npm >/dev/null; then
    echo "⚠  frontend/dist is missing and npm is not installed. Run 'git pull' to get the pre-built UI."
    exit 1
  fi
  echo "▶  Building frontend…"
  npm install --prefix "$SCRIPT_DIR/frontend"
  npm run --prefix "$SCRIPT_DIR/frontend" build
fi

echo "▶  Serving GUI on http://localhost:$PORT ($PYTHON)"
cd "$REPO_ROOT"
exec "$PYTHON" -m uvicorn gui.backend.main:app --host 0.0.0.0 --port "$PORT"
