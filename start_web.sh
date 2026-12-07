#!/usr/bin/env bash
set -euo pipefail

NO_BROWSER=0
for arg in "$@"; do
  case "$arg" in
    --no-browser|-NoBrowser)
      NO_BROWSER=1
      ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: ./start_web.sh [--no-browser]" >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$REPO_ROOT/app"
LOG_ROOT="$REPO_ROOT/logs"
BACKEND_URL="http://127.0.0.1:8765/api/ping"
FRONTEND_URL="http://127.0.0.1:1420"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

find_python() {
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
  elif command -v python >/dev/null 2>&1; then
    command -v python
  else
    echo "Python 3.10+ is not installed. Please install Python 3.10 or later." >&2
    exit 1
  fi
}

PYTHON_BIN="$(find_python)"
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "Node.js 18+ and npm are required. Please install Node.js." >&2
  exit 1
fi

if [[ ! -f "$APP_ROOT/package.json" ]]; then
  echo "app/package.json was not found." >&2
  exit 1
fi

if [[ ! -d "$APP_ROOT/node_modules" ]]; then
  echo "Installing frontend dependencies..."
  npm --prefix "$APP_ROOT" ci
fi

if ! "$PYTHON_BIN" -c "import flask, httpx, lxml" >/dev/null 2>&1; then
  echo "Installing Python dependencies..."
  "$PYTHON_BIN" -m pip install -r "$REPO_ROOT/requirements.txt"
fi

mkdir -p "$LOG_ROOT"

stop_port_listener() {
  local port="$1"
  if command -v lsof >/dev/null 2>&1; then
    local pids
    pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$pids" ]]; then
      kill $pids >/dev/null 2>&1 || true
      sleep 0.5
    fi
  fi
}

wait_http_ready() {
  local url="$1"
  local timeout_sec="$2"
  local deadline=$(( $(date +%s) + timeout_sec ))
  while [[ $(date +%s) -lt $deadline ]]; do
    if "$PYTHON_BIN" -c "import urllib.request, sys
try:
    with urllib.request.urlopen('$url', timeout=2) as r:
        sys.exit(0 if 200 <= r.status < 500 else 1)
except Exception:
    sys.exit(1)
" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.3
  done
  return 1
}

stop_port_listener 8765
stop_port_listener 1420

nohup "$PYTHON_BIN" "$REPO_ROOT/scripts/web_app.py" \
  >"$LOG_ROOT/backend.stdout.log" 2>"$LOG_ROOT/backend.stderr.log" &
BACKEND_PID=$!

if ! wait_http_ready "$BACKEND_URL" 30; then
  kill "$BACKEND_PID" >/dev/null 2>&1 || true
  echo "Backend startup failed. See logs/backend.stderr.log." >&2
  exit 1
fi

(
  cd "$APP_ROOT"
  nohup npm run dev:web -- --host 127.0.0.1 --port 1420 --strictPort \
    >"$LOG_ROOT/frontend.stdout.log" 2>"$LOG_ROOT/frontend.stderr.log" &
)

if ! wait_http_ready "$FRONTEND_URL" 45; then
  stop_port_listener 8765
  stop_port_listener 1420
  echo "Frontend startup failed. See logs/frontend.stderr.log." >&2
  exit 1
fi

echo "FYADR is ready at $FRONTEND_URL"
if [[ "$NO_BROWSER" -eq 0 ]]; then
  if command -v open >/dev/null 2>&1; then
    open "$FRONTEND_URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$FRONTEND_URL" >/dev/null 2>&1 || true
  fi
fi
