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
    python3 examples/client.py --nonfinite-demo    # 演示非有限值防护：auto 回退/显式不切换/额度不足
"""

from __future__ import annotations

import argparse
import json
import math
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


def demo_nonfinite(base_url: str) -> int:
    """非有限值（NaN/Inf）防护与 auto 同版快照路径切换的完整走查。

    输入特征与替换的权重**全部是有限值**，只是数值巨大，使 float64 在
    fused 合并乘法 ``A@B`` 阶段溢出为 Inf；小特征下 lowrank 路径仍全程
    有限，因此 auto 可以同版快照切换恢复。结束后把适配器激活回 v1。
    """
    ok = True
    line = "line_rework"
    rng = random.Random(20261208)

    def rand(scale: float) -> float:
        return rng.gauss(0.0, 1.0) * scale

    print("== 非有限值演示 0：把 line_rework 替换为“有限但巨大”的 r=2 权重（A@B 会溢出） ==")
    rank = 2
    A = [[rand(1e200) for _ in range(rank)] for _ in range(D)]
    B = [[rand(1e200) for _ in range(C)] for _ in range(rank)]
    status, resp = call(
        base_url, "POST", f"/admin/adapters/{line}/replace",
        {"A": A, "B": B, "rank": rank, "version": "demo-nonfinite-r2"},
    )
    if not (status == 200 and resp.get("ok")):
        print(f"替换失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:400]}")
        return 1
    print(f"  替换成功 version={resp['adapter']['version']}（权重元素均为有限值）")

    # 小特征：让 X@A / (XA)B 不溢出，lowrank 全程有限。
    items = [
        {"features": [rand(1e-210) for _ in range(D)], "adapter": line}
        for _ in range(8)
    ]

    print("== 非有限值演示 1：auto + 宽松预算，fused 溢出后自动切 lowrank（同版快照，已算组不重算） ==")
    status, resp = call(
        base_url, "POST", "/infer",
        {"items": items, "strategy": "auto", "mac_budget": 10**12,
         "weight_bytes_budget": 65536},
    )
    if status == 200 and resp.get("ok") and resp.get("recovered"):
        ev = resp["fallback_events"][0]
        g0 = resp["groups"][0]
        print(f"  恢复成功：{ev['from_strategy']}({ev['failure_stage']} 产出 Inf) "
              f"-> {ev['to_strategy']}；版号仍为 {ev['version']}")
        print(f"  组最终策略 planned={g0['planned_strategy']} final={g0['strategy']}；"
              f"失败尝试 MAC={ev['failed_attempt_macs']}，重算 MAC={ev['retry_macs']}")
        print(f"  整批实际 MAC={resp['usage']['macs']}（含失败尝试 "
              f"{resp['usage']['failed_attempt_macs']}），字节峰值="
              f"{resp['usage']['weight_bytes_peak']}，logits 全部有限="
              f"{all(math.isfinite(x) for row in resp['logits'] for x in row)}")
    else:
        ok = False
        print(f"  意外失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:400]}")

    print("== 非有限值演示 2：显式 strategy=fused，按约定不切换，返回 422 结构化错误 ==")
    status, resp = call(
        base_url, "POST", "/infer",
        {"items": items, "strategy": "fused", "mac_budget": 10**12,
         "weight_bytes_budget": 65536},
    )
    err = resp.get("error", {})
    fg = err.get("details", {}).get("failed_group", {})
    good = (status == 422 and err.get("code") == "NON_FINITE_RESULT"
            and fg.get("adapter") == line and fg.get("stage") == "A@B(merge)")
    print(f"  HTTP {status} code={err.get('code')}；产线={fg.get('adapter')} "
          f"版号={fg.get('version')} 环节={fg.get('stage')}")
    print(f"  实际用量={err.get('details', {}).get('actual_usage')}")
    if not good:
        ok = False

    print("== 非有限值演示 3：auto 但 MAC 预算只够原 fused 规划（1920），恢复需 2528 -> 422 额度不足 ==")
    status, resp = call(
        base_url, "POST", "/infer",
        {"items": items, "strategy": "auto", "mac_budget": 1920,
         "weight_bytes_budget": 65536},
    )
    err = resp.get("error", {})
    rec = err.get("details", {}).get("recovery", {})
    good = (status == 422 and err.get("code") == "NON_FINITE_RESULT"
            and rec.get("reason") == "RECOVERY_MAC_BUDGET_EXCEEDED"
            and rec.get("projected_total_macs") == 2528)
    print(f"  HTTP {status} code={err.get('code')} reason={rec.get('reason')} "
          f"合计需 {rec.get('projected_total_macs')} > 预算 1920，整批不出分")
    if not good:
        ok = False

    print("== 非有限值演示 4：预算放宽到 2528（含失败尝试）-> 边界含等号，恢复成功 ==")
    status, resp = call(
        base_url, "POST", "/infer",
        {"items": items, "strategy": "auto", "mac_budget": 2528,
         "weight_bytes_budget": 65536},
    )
    good = status == 200 and resp.get("recovered") and resp["usage"]["macs"] == 2528
    print(f"  HTTP {status} recovered={resp.get('recovered')} 实际 MAC={resp.get('usage', {}).get('macs')}")
    if not good:
        ok = False

    print("== 非有限值演示 5：激活回原始 v1，服务恢复样例状态 ==")
    status, resp = call(base_url, "POST", f"/admin/adapters/{line}/activate/v1")
    print(f"  HTTP {status} 当前版本={resp.get('adapter', {}).get('version') if status == 200 else resp}")
    if status != 200:
        ok = False

    print("CLIENT_OK nonfinite" if ok else "CLIENT_FAIL nonfinite")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="QC LoRA 服务 API 示例（纯标准库）")
    parser.add_argument("--base-url", default=__import__("os").environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--replace-demo", action="store_true", help="演示运行中换适配器/换秩")
    parser.add_argument("--budget-demo", action="store_true", help="演示两项额度限制")
    parser.add_argument("--nonfinite-demo", action="store_true",
                        help="演示非有限值防护：auto 回退/显式不切换/额度不足")
    args = parser.parse_args()

    if args.nonfinite_demo:
        return demo_nonfinite(args.base_url)
    if args.budget_demo:
        return demo_budget(args.base_url)
    if args.replace_demo:
        return demo_replace(args.base_url)
    return demo_infer(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
