#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-naive}"
SIZE="${2:-4096}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT_DIR}/hist_bench"
IMG="${ROOT_DIR}/data/img_${SIZE}.pgm"
OUT_DIR="${ROOT_DIR}/results"
OUT_BASE="${OUT_DIR}/report_${VARIANT}_${SIZE}"

if [[ ! -f "${BIN}" ]]; then
    echo "Error: '${BIN}' not found. Run 'make' first."
    exit 1
fi

if [[ ! -f "${IMG}" ]]; then
    echo "Error: '${IMG}' not found."
    exit 1
fi

mkdir -p "${OUT_DIR}"

echo "Profiling '${VARIANT}' on ${SIZE}x${SIZE}..."
sudo /usr/bin/ncu \
    --set full \
    --launch-skip 1 \
    --launch-count 1 \
    -o "${OUT_BASE}" \
    -f \
    "${BIN}" "${IMG}"

sudo chown "$USER:$USER" "${OUT_BASE}.ncu-rep"
echo "Report saved to: ${OUT_BASE}.ncu-rep"