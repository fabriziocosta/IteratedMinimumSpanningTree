#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

if ! command -v npm >/dev/null 2>&1; then
  printf '%s\n' 'Node.js and npm are required for the first launch. Install Node.js 20 or newer, then double-click this launcher again.' >&2
  exit 1
fi
if ! node -e 'if (Number(process.versions.node.split(".")[0]) < 20) process.exit(1)' >/dev/null 2>&1; then
  printf '%s\n' 'Node.js 20 or newer is required for the first launch.' >&2
  exit 1
fi

PYTHON_BASE=${PYTHON:-}
if [ -z "$PYTHON_BASE" ]; then
  # Prefer a Python version with broad scientific-package wheel support.
  for candidate in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BASE=$candidate
      break
    fi
  done
fi
if [ -z "$PYTHON_BASE" ] || ! command -v "$PYTHON_BASE" >/dev/null 2>&1; then
  printf '%s\n' 'Python 3.10 or newer is required.' >&2
  exit 1
fi

VENV_DIR="$SCRIPT_DIR/.venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  printf '%s\n' 'Creating the app Python environment.'
  "$PYTHON_BASE" -m venv "$VENV_DIR"
fi
PYTHON_BIN="$VENV_DIR/bin/python"
PYTHON_VERSION=$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))'; then
  printf '%s\n' "Python 3.10 or newer is required; found $PYTHON_VERSION." >&2
  exit 1
fi

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$SCRIPT_DIR"
if ! "$PYTHON_BIN" -c 'import datashader, fastapi, imste, multipart, networkx, nsppk, numpy, pandas, PIL, pydot, scipy, sentence_transformers, sklearn, skopt, uvicorn' >/dev/null 2>&1; then
  printf '%s\n' 'Installing IMSTE and app dependencies into webapp/.venv (first launch only).'
  "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

cd "$SCRIPT_DIR/frontend"
if [ ! -d node_modules ]; then
  printf '%s\n' 'Installing the frontend dependencies (first launch only).'
  npm ci
fi
npm run build

cd "$REPO_DIR"
APP_URL="http://${IMSTE_WEBAPP_HOST:-127.0.0.1}:${IMSTE_WEBAPP_PORT:-8000}"
printf '%s\n' "Starting IMSTE Explorer locally at $APP_URL. Press Ctrl+C to stop."
"$PYTHON_BIN" -m uvicorn webapp.backend.app.main:app \
  --host "${IMSTE_WEBAPP_HOST:-127.0.0.1}" --port "${IMSTE_WEBAPP_PORT:-8000}" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT INT TERM

attempt=0
while [ "$attempt" -lt 45 ]; do
  if "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('$APP_URL/api/health', timeout=1).read()" >/dev/null 2>&1; then
    if [ "${IMSTE_WEBAPP_OPEN_BROWSER:-1}" != 0 ]; then
      if command -v open >/dev/null 2>&1; then
        open "$APP_URL" >/dev/null 2>&1 || true
      elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$APP_URL" >/dev/null 2>&1 || true
      fi
    fi
    break
  fi
  attempt=$((attempt + 1))
  sleep 1
done

wait "$SERVER_PID"
