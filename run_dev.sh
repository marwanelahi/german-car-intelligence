#!/usr/bin/env bash
# Starts the API (port 8000) and the React page (port 5173) together.
# Press Ctrl+C once to stop both.
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate

uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

echo "Waiting for the API to load the model..."
for i in $(seq 1 40); do
  curl -s http://127.0.0.1:8000/health > /dev/null && break
  sleep 1
done

cd frontend && npm run dev
