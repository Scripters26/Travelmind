#!/usr/bin/env bash
set -euo pipefail

export PYTHON_BACKEND_URL="${PYTHON_BACKEND_URL:-http://127.0.0.1:8000}"
export SERVE_STATIC="${SERVE_STATIC:-true}"

uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

cleanup() {
  kill -TERM "$UVICORN_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait briefly for FastAPI to accept local loopback traffic
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

node --enable-source-maps artifacts/api-server/dist/index.mjs &
NODE_PID=$!

# Exit if either process terminates
wait -n "$UVICORN_PID" "$NODE_PID"
EXIT_CODE=$?
kill -TERM "$UVICORN_PID" "$NODE_PID" 2>/dev/null || true
exit "$EXIT_CODE"
