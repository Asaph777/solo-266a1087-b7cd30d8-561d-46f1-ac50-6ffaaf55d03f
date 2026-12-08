#!/usr/bin/env bash
# 容器入口：确保本地 float64 权重样例存在，然后执行传入的命令（默认 uvicorn）。
set -euo pipefail

WEIGHTS_DIR="${QC_WEIGHTS_DIR:-/app/weights}"

if [ ! -f "$WEIGHTS_DIR/manifest.json" ]; then
  echo "[entrypoint] $WEIGHTS_DIR/manifest.json 不存在，生成确定性 float64 权重样例..."
  python /app/scripts/generate_samples.py
fi

exec "$@"
