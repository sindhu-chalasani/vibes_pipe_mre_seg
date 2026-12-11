# Shared setup for run_dev.sh / run_prod.sh (sourced, not executed).
# Uses whatever python/npm are on PATH, so activate your venv (or conda env) first.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

ENV_FILE="$SCRIPT_DIR/.env"
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
else
  echo "⚠  $ENV_FILE not found. Copy gui/.env.example to gui/.env and fill in your paths."
  exit 1
fi

PORT="${PORT:-8000}"
PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
if [ -z "$PYTHON" ]; then
  echo "⚠  No python found on PATH. Activate your environment first (e.g. source ~/venvs/vibes/bin/activate)."
  exit 1
fi
if ! "$PYTHON" -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "⚠  $PYTHON is missing the GUI dependencies. Run:"
  echo "     $PYTHON -m pip install -r $SCRIPT_DIR/backend/requirements.txt"
  exit 1
fi
