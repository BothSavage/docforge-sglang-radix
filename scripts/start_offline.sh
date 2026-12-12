#!/usr/bin/env bash
# One-click offline startup script for DocForge Offline Copilot (SGLang × Datawhale Hackathon)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${DOCFORGE_HOST:-127.0.0.1}"
PORT="${DOCFORGE_PORT:-8080}"
SGLANG_URL="${SGLANG_URL:-http://localhost:30000/v1}"
MODEL="${SGLANG_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}"
MODE="${DOCFORGE_MODE:-auto}"

echo "============================================================"
echo "  DocForge Offline Copilot · SGLang RadixAttention Suite"
echo "============================================================"
echo "  Project Root : ${ROOT_DIR}"
echo "  Web UI URL   : http://${HOST}:${PORT}"
echo "  SGLang URL   : ${SGLANG_URL} (mode=${MODE})"
echo "  Offline UI   : 100% Zero-CDN / Air-Gapped Compliant"
echo "============================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Please install Python 3.10+." >&2
  exit 1
fi

cd "${ROOT_DIR}"
exec python3 -m app.server \
  --host "${HOST}" \
  --port "${PORT}" \
  --sglang-url "${SGLANG_URL}" \
  --model "${MODEL}" \
  --mode "${MODE}"
