#!/usr/bin/env bash
set -euo pipefail

PORT="${VOCATUNER_PORT:-7860}"
DATA_DIR="${VOCATUNER_DATA_DIR:-/workspace/vocatuner_data}"
ENVS_DIR="${VOCATUNER_ENVS_DIR:-/tmp/vocatuner-envs}"
TOKEN="${VOCATUNER_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')}"

if command -v vocatuner >/dev/null 2>&1; then
  VOCATUNER_BIN="vocatuner"
elif [ -x "./.venv/bin/vocatuner" ]; then
  VOCATUNER_BIN="./.venv/bin/vocatuner"
else
  echo "vocatuner binary not found. Activate your virtualenv or install with: pip install -e '.[audio]'" >&2
  exit 1
fi

echo "Starting VocaTuner on 0.0.0.0:${PORT}"
echo "Access URL: http://localhost:${PORT}/?token=${TOKEN}"
exec "${VOCATUNER_BIN}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --data-dir "${DATA_DIR}" \
  --envs-dir "${ENVS_DIR}" \
  --token "${TOKEN}"
