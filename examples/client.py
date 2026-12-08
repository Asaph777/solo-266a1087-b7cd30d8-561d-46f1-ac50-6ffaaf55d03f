#!/usr/bin/env python3
"""QC LoRA 混批推理服务的可运行 API 示例（仅用 Python 标准库）。

用法::

    # 先启动服务（任选其一）：
    docker compose up --build          # 在仓库根目录
    # 或： uvicorn app.api:app --host 0.0.0.0 --port 8000
    # （首次需先 python scripts/generate_samples.py）

    python3 examples/client.py                     # 健康检查 + 示例混批评分
    python3 examples/client.py --base-url http://127.0.0.1:8000
    python3 examples/client.py --replace-demo      # 运行中替换适配器（含换秩）后再评分
    python3 examples/client.py --budget-demo       # 演示两项额度超限时的推理前拒绝
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REQUEST = ROOT / "examples" / "sample_request.json"
D = 32
C = 6


def call(base_url: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}
    except urllib.error.URLError as exc:
        print(f"[client] 无法连接 {url}：{exc.reason}", file=sys.stderr)
        print("[client] 请先启动服务：docker compose up --build 或 uvicorn app.api:app", file=sys.stderr)
        sys.exit(2)


def load_sample_body() -> tuple[dict[str, Any], str]:
    if DEFAULT_REQUEST.is_file():
        return json.loads(DEFAULT_REQUEST.read_text(encoding="utf-8")), str(DEFAULT_REQUEST)
    rnd = random.Random(7)
    items = []
    for i in range(6):
        items.append(
            {
                "features": [round(rnd.uniform(-1.0, 1.0), 6) for _ in range(D)],
                "adapter": ["line_assembly", "line_packaging", "line_rework"][i % 3],
            }
        )
    return (
        {"mac_budget": 100_000, "weight_bytes_budget": 65_536, "strategy": "auto", "items": items},
        "内置构造（未找到 examples/sample_request.json）",
    )


def show_infer_summary(resp: dict[str, Any]) -> None:
    print(f"  返回 {resp['item_count']} 条原序 logits，维度 {resp['logit_dim']}（dtype={resp['dtype']}）")
    print(f"  版号 versions = {json.dumps(resp['versions'], ensure_ascii=False)}")
    print(f"  实际用量 usage = {json.dumps(resp['usage'], ensure_ascii=False)}")
    print("  分组方案 groups:")
    for g in resp["groups"]:
        print(
            f"    - {g['adapter']}@{g['version']} n={g['count']} r={g['rank']} "
            f"strategy={g['strategy']} macs={g['macs']} bytes_peak={g['weight_bytes_peak']} "
            f"{g['elapsed_ms']}ms"
        )
    first = resp["logits"][0]
    print("  第 1 条 logits（前 6 维）= ", [round(float(x), 4) for x in first[:C]])


def demo_infer(base_url: str) -> int:
    print("== 1) GET /health ==")
    status, health = call(base_url, "GET", "/health")
    if status != 200:
        print(f"健康检查失败 HTTP {status}: {health}")
        return 1
    print(
        f"  status={health['status']}  W shape={health['base']['shape']} "
        f"adapters={[a['name'] + '@' + a['current_version'] for a in health['adapters']]}"
    )

    print("== 2) POST /infer（混批 + 双预算 + auto 规划）==")
    body, src = load_sample_body()
    print(f"  请求来源：{src}；items={len(body['items'])}；"
          f"mac_budget={body.get('mac_budget')}；weight_bytes_budget={body.get('weight_bytes_budget')}")
    status, resp = call(base_url, "POST", "/infer", body)
    if status != 200 or not resp.get("ok"):
        print(f"推理失败 HTTP {status}：{json.dumps(resp, ensure_ascii=False, indent=2)}")
        return 1
    show_infer_summary(resp)
    print("CLIENT_OK infer")
    return 0


def demo_replace(base_url: str) -> int:
    print("== 运行中替换 line_assembly（新秩 r=5，float64 随机权重）==")
    rnd = random.Random(42)
    rank = 5
    A = [[round(rnd.gauss(0.0, 0.25), 6) for _ in range(rank)] for _ in range(D)]
    B = [[round(rnd.gauss(0.0, 0.25), 6) for _ in range(C)] for _ in range(rank)]
    status, resp = call(
        base_url,
        "POST",
        "/admin/adapters/line_assembly/replace",
        {"A": A, "B": B, "rank": rank, "version": "demo-r5"},
    )
    if status != 200 or not resp.get("ok"):
        print(f"替换失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False, indent=2)}")
        return 1
    new_version = resp["adapter"]["version"]
    print(f"  替换成功：version={new_version} rank={resp['adapter']['rank']} "
          f"A={resp['adapter']['A_shape']} B={resp['adapter']['B_shape']}")
    print(f"  服务提示：{resp['message']}")

    print("== 替换后立即发起新批次（4 条 line_assembly）==")
    items = [
        {
            "features": [round(rnd.uniform(-1.0, 1.0), 6) for _ in range(D)],
            "adapter": "line_assembly",
        }
        for _ in range(4)
    ]
    status, resp = call(
        base_url,
        "POST",
        "/infer",
        {"items": items, "mac_budget": 1_000_000, "weight_bytes_budget": 65_536, "strategy": "auto"},
    )
    if status != 200:
        print(f"替换后推理失败 HTTP {status}: {resp}")
        return 1
    show_infer_summary(resp)
    if resp["versions"]["line_assembly"] != new_version:
        print(f"[client] 版号不一致：期望 {new_version}，实际 {resp['versions']}")
        return 1
    print("CLIENT_OK replace")
    return 0


def demo_budget(base_url: str) -> int:
    body, _ = load_sample_body()
    ok = True

    print("== 额度限制 1：mac_budget=1（低于任何路径的主乘下限），应在推理前 400 拒绝 ==")
    bad_mac = json.loads(json.dumps(body))
    bad_mac["mac_budget"] = 1
    status, resp = call(base_url, "POST", "/infer", bad_mac)
    err = resp.get("error", {})
    print(f"  HTTP {status} code={err.get('code')}")
    print(f"  reason: {err.get('message')}")
    if not (status == 400 and err.get("code") == "BUDGET_INFEASIBLE"):
        ok = False

    print("== 额度限制 2：强制 fused 且 weight_bytes_budget=1024（fused 需 1536 字节），应 400 拒绝 ==")
    bad_bytes = json.loads(json.dumps(body))
    bad_bytes["strategy"] = "fused"
    bad_bytes["weight_bytes_budget"] = 1024
    bad_bytes["mac_budget"] = 10**12
    status, resp = call(base_url, "POST", "/infer", bad_bytes)
    err = resp.get("error", {})
    print(f"  HTTP {status} code={err.get('code')}")
    print(f"  reason: {err.get('message')}")
    if not (status == 400 and err.get("code") == "BUDGET_INFEASIBLE"):
        ok = False

    print("== 对照：auto + 同样 1024 字节上限，规划器自动改走 lowrank，应成功 ==")
    fallback = json.loads(json.dumps(body))
    fallback["strategy"] = "auto"
    fallback["weight_bytes_budget"] = 1024
    fallback["mac_budget"] = 10**12
    status, resp = call(base_url, "POST", "/infer", fallback)
    if status == 200 and resp.get("ok"):
        print(f"  HTTP 200；峰值字节={resp['usage']['weight_bytes_peak']}；"
              f"策略={[g['strategy'] for g in resp['groups']]}")
    else:
        print(f"  意外失败 HTTP {status}: {resp}")
        ok = False

    print("CLIENT_OK budget" if ok else "CLIENT_FAIL budget")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="QC LoRA 服务 API 示例（纯标准库）")
    parser.add_argument("--base-url", default=__import__("os").environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--replace-demo", action="store_true", help="演示运行中换适配器/换秩")
    parser.add_argument("--budget-demo", action="store_true", help="演示两项额度限制")
    args = parser.parse_args()

    if args.budget_demo:
        return demo_budget(args.base_url)
    if args.replace_demo:
        return demo_replace(args.base_url)
    return demo_infer(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
