#!/bin/bash
# One-command demo: service (final frozen CRNN, no auto-accept) + 6 sample records + analyst panel.
# Usage:  bash demo_baslat.sh      (stop with Ctrl+C; temporary DB in /tmp, real data untouched)
# Panel: http://localhost:8501   API docs: http://localhost:8000/docs
cd "$(dirname "$0")" || exit 1

for port in 8000 8501; do
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/"; then
    echo "Port $port is already in use. Stop the other process first (or the previous demo)." >&2
    exit 1
  fi
done

export FAZ_MODEL=${FAZ_MODEL:-crnn-final}
export FAZ_DB=/tmp/demo.db FAZ_ARSIV=/tmp/demo_arsiv
rm -f /tmp/demo.db
.venv/bin/uvicorn servis.api:app --port 8000 > /tmp/demo_api.log 2>&1 &
API=$!
PANEL=""
trap 'kill $API $PANEL 2>/dev/null' EXIT INT TERM

echo "Starting service (model: $FAZ_MODEL) ..."
for i in $(seq 1 90); do
  curl -s -m 2 http://127.0.0.1:8000/saglik > /dev/null && break
  sleep 2
done
curl -s -m 2 http://127.0.0.1:8000/saglik > /dev/null || { echo "Service did not start, see /tmp/demo_api.log" >&2; exit 1; }

echo "Loading sample records ..."
.venv/bin/python -m servis.ornek_yukle us7000pufs 6

.venv/bin/streamlit run servis/panel.py --server.port 8501 --server.headless true > /tmp/demo_panel.log 2>&1 &
PANEL=$!
echo
echo "Ready: open http://localhost:8501   (Ctrl+C to stop)"
wait $PANEL
