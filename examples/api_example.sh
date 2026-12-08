#!/usr/bin/env bash
# 可运行的 API 走查示例。
#
# 前置：在仓库根目录执行 `docker compose up --build`（或先
# `python scripts/generate_samples.py` 再 `uvicorn app.api:app --port 8000`）。
#
# 运行：
#   bash examples/api_example.sh
#   BASE_URL=http://127.0.0.1:8000 bash examples/api_example.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

echo "== [1/5] 健康检查与已注册适配器 =="
curl -fsS "$BASE_URL/health" | python3 -m json.tool

echo
echo "== [2/5] 混批推理：examples/sample_request.json（19 条 / 3 条线 / 双预算 / auto）=="
curl -fsS -X POST "$BASE_URL/infer" \
  -H 'Content-Type: application/json' \
  --data-binary @"$ROOT/examples/sample_request.json" \
  | python3 -m json.tool

echo
echo "== [3/5] 运行中替换 line_assembly 并换秩（r=5），随后新批次评分 =="
python3 "$HERE/client.py" --base-url "$BASE_URL" --replace-demo

echo
echo "== [4/5] 两项额度限制的拒绝/回退演示 =="
python3 "$HERE/client.py" --base-url "$BASE_URL" --budget-demo

echo
echo "== [5/5] 非有限值（NaN/Inf）防护：auto 同版快照回退 / 显式不切换 / 额度不足 =="
python3 "$HERE/client.py" --base-url "$BASE_URL" --nonfinite-demo

echo
echo "API_EXAMPLE_OK"
