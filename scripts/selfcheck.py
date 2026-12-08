#!/usr/bin/env python3
"""交付前自测：两项额度限制、原序 logits 数值复核、运行中换版交错。

两种运行方式::

    # 自动拉起 uvicorn 子进程（默认 127.0.0.1:18080）
    /tmp/qcvenv/bin/python scripts/selfcheck.py
    python scripts/selfcheck.py        # 需已安装 numpy/fastapi/uvicorn/pyyaml

    # 对已经在跑的服务测试（例如 docker compose up 之后）
    python scripts/selfcheck.py --base-url http://127.0.0.1:8000

产出：
    * 控制台逐项 PASS/FAIL；
    * reports/selfcheck_result.json 结构化结果；
    * reports/server.log 子进程服务日志（仅自动拉起模式）。

退出码 0 表示全部通过。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 进程内大矩阵交错测试需要拉大计算窗口：单线程 BLAS 使大 GEMM 持续更久。
# 必须在 import numpy 之前设置。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from app.costs import GroupSpec, plan_batch  # noqa: E402
from app.engine import (  # noqa: E402
    NonFiniteResultError,
    execute_batch,
    execute_batch_auto,
)
from app.errors import BudgetInfeasible  # noqa: E402
from app.weights import WeightRegistry, load_registry  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

CHECKS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)[:3000]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def http_request(method: str, url: str, body: dict | None = None, timeout: int = 180):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}


def wait_health(base: str, timeout: float = 45.0) -> dict:
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            status, body = http_request("GET", base + "/health", timeout=5)
            if status == 200:
                return body
            last = f"HTTP {status}"
        except Exception as exc:  # 服务尚未起来
            last = repr(exc)
        time.sleep(0.5)
    raise RuntimeError(f"服务在 {timeout}s 内未就绪：{last}")


# ---------------------------------------------------------------------------
# 数值复核
# ---------------------------------------------------------------------------
def build_reference(
    feats: list[np.ndarray],
    adapter_seq: list[str],
    versions: dict[str, str],
    strategies: dict[str, str],
    known: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    W: np.ndarray,
    C: int,
) -> np.ndarray:
    out = np.empty((len(feats), C), dtype=np.float64)
    groups: dict[str, list[int]] = {}
    for i, a in enumerate(adapter_seq):
        groups.setdefault(a, []).append(i)
    for a, idxs in groups.items():
        A, B = known[a][versions[a]]
        X = np.stack([feats[i] for i in idxs])
        if strategies[a] == "fused":
            y = X @ ((A @ B) + W)
        else:
            y = X @ W + (X @ A) @ B
        out[np.asarray(idxs, dtype=np.intp), :] = y
    return out


def verify_response(
    tag: str,
    status: int,
    resp: dict,
    feats: list[np.ndarray],
    adapter_seq: list[str],
    known: dict,
    W: np.ndarray,
    C: int,
    expected_status: int = 200,
) -> float | None:
    if status != expected_status or not resp.get("ok"):
        check(tag + " HTTP/ok", False, f"status={status} resp={json.dumps(resp, ensure_ascii=False)[:800]}")
        return None
    logits = np.asarray(resp["logits"], dtype=np.float64)
    versions = resp["versions"]
    strategies = {g["adapter"]: g["strategy"] for g in resp["groups"]}
    missing = [f"{a}@{versions.get(a)}" for a in set(adapter_seq) if versions.get(a) not in known.get(a, {})]
    if missing:
        check(tag + " 版号权重可复核", False, f"known 中缺少 {missing}")
        return None
    ref = build_reference(feats, adapter_seq, versions, strategies, known, W, C)
    shape_ok = logits.shape == ref.shape == (len(feats), C)
    max_err = float(np.max(np.abs(logits - ref))) if shape_ok else float("inf")
    ok = shape_ok and np.allclose(logits, ref, rtol=1e-10, atol=1e-9)
    check(
        tag + " 原序 logits 与受理版权重一致",
        ok,
        f"shape={logits.shape} max_abs_err={max_err:.3e} versions={versions} strategies={strategies}",
    )
    # 用量与规划自洽
    usage = resp["usage"]
    sum_group_macs = sum(g["macs"] for g in resp["groups"])
    check(
        tag + " 实际 MAC 与分组核算一致",
        usage["macs"] == sum_group_macs and usage["macs"] > 0,
        f"usage.macs={usage['macs']} sum(group.macs)={sum_group_macs}",
    )
    peak = usage["weight_bytes_peak"]
    plan_peak = resp["plan"]["weight_bytes_peak"]
    check(tag + " 字节峰值与规划一致", peak == plan_peak, f"actual={peak} planned={plan_peak}")
    return max_err


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=None, help="对已运行服务测试；不指定则自动拉起 uvicorn")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()

    started_at = time.time()
    server_proc: subprocess.Popen | None = None
    server_log = None
    base = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"

    try:
        # ---- 0. 权重样例与注册表 ----
        reg = load_registry(ROOT / "weights")
        D, C = reg.d, reg.c
        W = reg.W
        check("本地 float64 权重样例加载", W.dtype == np.float64 and W.shape == (D, C) and D >= 8 and C >= 2,
              f"W{W.shape} {W.dtype} adapters={reg.adapter_names()}")

        known: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for name in reg.adapter_names():
            snap = reg.get_current(name)
            known[name] = {snap.version: (snap.A.copy(), snap.B.copy())}
        check("三个质检线适配器初始版本 v1（秩 4/8/2）",
              {n: reg.get_current(n).rank for n in reg.adapter_names()} ==
              {"line_assembly": 4, "line_packaging": 8, "line_rework": 2},
              str({n: reg.get_current(n).rank for n in reg.adapter_names()}))

        # ---- 1. 启动 / 连接服务 ----
        if args.base_url:
            health = wait_health(base)
            check("连接已有服务 /health", health.get("status") == "ok", base)
        else:
            log_path = REPORTS / "server.log"
            server_log = log_path.open("w", encoding="utf-8")
            env = os.environ.copy()
            env["QC_WEIGHTS_DIR"] = str(ROOT / "weights")
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            env["OPENBLAS_NUM_THREADS"] = "2"
            env["OMP_NUM_THREADS"] = "2"
            server_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.api:app",
                 "--host", "127.0.0.1", "--port", str(args.port), "--log-level", "warning"],
                cwd=str(ROOT), env=env, stdout=server_log, stderr=subprocess.STDOUT,
            )
            try:
                health = wait_health(base)
                check("自动拉起 uvicorn 并通过 /health", health.get("status") == "ok",
                      f"pid={server_proc.pid} base={base}")
            except Exception:
                server_log.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                check("自动拉起 uvicorn 并通过 /health", False, tail)
                raise

        # ---- 2. 健康检查内容 ----
        st, body = http_request("GET", base + "/health")
        check("GET /health 200 且含底座/适配器", st == 200 and body["base"]["shape"] == [D, C]
              and {a["name"] for a in body["adapters"]} == set(known), f"HTTP {st}")

        # ---- 3. 混批：跨三条线、顺序故意交错，双预算宽松，auto ----
        rng = np.random.default_rng(20261207)
        seq = ["line_packaging", "line_assembly", "line_rework", "line_assembly",
               "line_packaging", "line_assembly", "line_rework", "line_packaging",
               "line_assembly", "line_rework"]
        feats = [rng.normal(size=D) * 0.8 for _ in seq]
        batch = {
            "items": [{"features": f.tolist(), "adapter": a} for f, a in zip(feats, seq)],
            "mac_budget": 10**12,
            "weight_bytes_budget": 10**9,
            "strategy": "auto",
        }
        st, resp = http_request("POST", base + "/infer", batch)
        max_err = verify_response("T2 交错混批 auto", st, resp, feats, seq, known, W, C)
        check("T2 返回原序与版号字段", st == 200 and len(resp.get("logits", [])) == len(seq)
              and len(resp.get("item_versions", [])) == len(seq)
              and all(v == "v1" for v in resp.get("item_versions", [])),
              f"versions={resp.get('versions')}")
        check("T2 预算合规标记", resp.get("usage", {}).get("mac_within_budget") is True
              and resp["usage"]["weight_bytes_within_budget"] is True)

        # ---- 4. MAC 额度限制：低于两条路径共同的主乘下限 N*d*c ----
        mandatory = len(seq) * D * C
        bad_mac = json.loads(json.dumps(batch))
        bad_mac["mac_budget"] = mandatory - 1
        st, resp = http_request("POST", base + "/infer", bad_mac)
        err = resp.get("error", {})
        check("T3a MAC 预算不足 → 400 BUDGET_INFEASIBLE（推理前拒绝）",
              st == 400 and err.get("code") == "BUDGET_INFEASIBLE"
              and err.get("details", {}).get("reason") == "MAC_BUDGET_EXCEEDED",
              f"HTTP {st} code={err.get('code')} required={err.get('details', {}).get('required_macs')} budget={mandatory - 1}")
        check("T3b 拒绝原因含中文说明与下限核算",
              "乘加数" in err.get("message", "") and f"{mandatory:,}" in err.get("message", ""),
              err.get("message", "")[:260])

        # 直接调用规划器/核心处理，证明核算阶段抛错、引擎不会被调用
        specs = [GroupSpec(a, "v1", tuple(i for i, x in enumerate(seq) if x == a),
                           sum(1 for x in seq if x == a), reg.get_current(a).rank)
                 for a in dict.fromkeys(seq)]
        try:
            plan_batch(specs=specs, d=D, c=C, mac_budget=1, weight_bytes_budget=None)
            check("T3c 规划器对不可能 MAC 预算抛 BudgetInfeasible", False, "未抛错")
        except BudgetInfeasible as exc:
            check("T3c 规划器对不可能 MAC 预算抛 BudgetInfeasible", True, exc.code)

        from app.api import handle_infer
        try:
            handle_infer(bad_mac, reg)
            check("T3d handle_infer 在推理前拒绝（无引擎执行）", False, "未抛错")
        except BudgetInfeasible as exc:
            reason = exc.details.get("reason")
            check("T3d handle_infer 在推理前拒绝（无引擎执行）",
                  reason == "MAC_BUDGET_EXCEEDED", f"code={exc.code} reason={reason}")

        # ---- 5. MAC 预算恰好等于 auto 最小组合 → 必须完成且用量精确 ----
        exact_plan = plan_batch(specs=specs, d=D, c=C, mac_budget=None,
                                weight_bytes_budget=None, strategy_pref="auto")
        exact_body = json.loads(json.dumps(batch))
        exact_body["mac_budget"] = exact_plan.macs
        exact_body["weight_bytes_budget"] = 10**9
        st, resp = http_request("POST", base + "/infer", exact_body)
        check("T4 MAC 预算=核算值（边界含等号）→ 200", st == 200 and resp.get("ok"),
              f"plan.macs={exact_plan.macs} status={st}")
        if st == 200:
            check("T4 实际 MAC 与规划精确相等且不超预算",
                  resp["usage"]["macs"] == exact_plan.macs == exact_body["mac_budget"],
                  f"actual={resp['usage']['macs']} planned={exact_plan.macs}")
            verify_response("T4 边界预算评分", st, resp, feats, seq, known, W, C)

        # 字段别名兼容性
        alias_body = {"max_macs": 10**12, "max_weight_bytes": 10**9, "mode": "auto",
                      "samples": [{"x": f.tolist(), "adapter_name": a}
                                  for f, a in zip(feats[:3], seq[:3])]}
        st, resp = http_request("POST", base + "/score", alias_body)
        check("T5 预算/字段别名与 /score 路由兼容", st == 200 and resp.get("ok")
              and resp["item_count"] == 3, f"HTTP {st} {resp.get('error', '')}")

        # 不带预算 = 不限
        no_budget = {"items": batch["items"][:2]}
        st, resp = http_request("POST", base + "/infer", no_budget)
        check("T5b 省略两项预算时按不限处理 → 200", st == 200 and resp.get("ok"), f"HTTP {st}")

        # ---- 6. 字节额度：fused 强制 + 小上限 → 拒绝 ----
        fused_bytes_need = D * C * 8
        bad_bytes = json.loads(json.dumps(batch))
        bad_bytes["strategy"] = "fused"
        bad_bytes["weight_bytes_budget"] = 1024
        bad_bytes["mac_budget"] = 10**12
        st, resp = http_request("POST", base + "/infer", bad_bytes)
        err = resp.get("error", {})
        check("T6a 强制 fused 且字节上限 1024 < 所需 %d → 400" % fused_bytes_need,
              st == 400 and err.get("code") == "BUDGET_INFEASIBLE"
              and err.get("details", {}).get("required_weight_bytes") == fused_bytes_need,
              f"HTTP {st} code={err.get('code')}")
        check("T6b 字节拒绝原因说明中间完整权重与替代路径",
              "字节" in err.get("message", "") and f"{fused_bytes_need:,}" in err.get("message", "")
              and "lowrank" in err.get("message", ""), err.get("message", "")[:260])

        # ---- 7. 字节上限约束下 auto 自动回退 lowrank ----
        fallback = json.loads(json.dumps(batch))
        fallback["strategy"] = "auto"
        fallback["weight_bytes_budget"] = 1024
        fallback["mac_budget"] = 10**12
        st, resp = http_request("POST", base + "/infer", fallback)
        ok_fb = st == 200 and resp.get("ok") and all(g["strategy"] == "lowrank" for g in resp["groups"]) \
            and resp["usage"]["weight_bytes_peak"] == 0
        check("T7 字节预算 1024 时 auto 全组改走 lowrank 且峰值字节=0", ok_fb,
              f"strategies={[g['strategy'] for g in resp.get('groups', [])]} "
              f"peak={resp.get('usage', {}).get('weight_bytes_peak')}")
        if st == 200:
            verify_response("T7 lowrank 回退数值", st, resp, feats, seq, known, W, C)

        # ---- 8. 字节边界：单组 n=16 assembly（fused 更省 MAC）----
        n16 = 16
        f16 = [rng.normal(size=D) * 0.8 for _ in range(n16)]
        seq16 = ["line_assembly"] * n16
        body16 = {"items": [{"features": f.tolist(), "adapter": "line_assembly"} for f in f16],
                  "mac_budget": 10**12, "weight_bytes_budget": fused_bytes_need, "strategy": "auto"}
        st, resp = http_request("POST", base + "/infer", body16)
        g0 = resp.get("groups", [{}])[0] if st == 200 else {}
        check("T8a 字节预算恰为 %d 时 fused 可行且被选中（n=16 fused 更省）" % fused_bytes_need,
              st == 200 and g0.get("strategy") == "fused"
              and resp.get("usage", {}).get("weight_bytes_peak") == fused_bytes_need
              and resp["usage"]["macs"] == 32 * 4 * 6 + n16 * D * C,
              f"HTTP {st} group={g0}")
        if st == 200:
            verify_response("T8a fused 边界数值", st, resp, f16, seq16, known, W, C)

        body16_tight = json.loads(json.dumps(body16))
        body16_tight["weight_bytes_budget"] = fused_bytes_need - 1
        st, resp = http_request("POST", base + "/infer", body16_tight)
        g0 = resp.get("groups", [{}])[0] if st == 200 else {}
        check("T8b 字节预算 %d（差 1）→ auto 回退 lowrank，200 完成" % (fused_bytes_need - 1),
              st == 200 and g0.get("strategy") == "lowrank"
              and resp["usage"]["weight_bytes_peak"] == 0
              and resp["usage"]["macs"] == n16 * D * C + n16 * 4 * D + n16 * 4 * C,
              f"HTTP {st} strategy={g0.get('strategy')} macs={resp.get('usage', {}).get('macs')}")
        if st == 200:
            verify_response("T8b lowrank 回退数值", st, resp, f16, seq16, known, W, C)

        # ---- 9. 错误请求：未知适配器 / 特征长度 / 非有限值 ----
        st, resp = http_request("POST", base + "/infer",
                                {"items": [{"features": [0.1] * D, "adapter": "ghost_line"}],
                                 "mac_budget": 10**12})
        check("T9a 未知适配器 → 404 ADAPTER_NOT_FOUND",
              st == 404 and resp.get("error", {}).get("code") == "ADAPTER_NOT_FOUND",
              f"HTTP {st} {resp.get('error', {}).get('code')}")

        st, resp = http_request("POST", base + "/infer",
                                {"items": [{"features": [0.1] * (D - 1), "adapter": "line_rework"}]})
        check("T9b 特征长度错误 → 400 FEATURE_INVALID",
              st == 400 and resp.get("error", {}).get("code") == "FEATURE_INVALID",
              f"HTTP {st} {resp.get('error', {}).get('message', '')[:120]}")

        st, resp = http_request("POST", base + "/infer",
                                {"items": [{"features": [float("nan")] + [0.0] * (D - 1),
                                            "adapter": "line_rework"}]})
        check("T9c 特征含 NaN → 400 FEATURE_INVALID",
              st == 400 and resp.get("error", {}).get("code") == "FEATURE_INVALID", f"HTTP {st}")

        # ---- 10. 运行中替换适配器并改变秩（HTTP）----
        rng_r = np.random.default_rng(101)
        r2 = 6
        A2 = (rng_r.standard_normal((D, r2)) * 0.25).astype(np.float64)
        B2 = (rng_r.standard_normal((r2, C)) * 0.25).astype(np.float64)
        # 先登记到本地复核表，再发替换（消除“服务已换、复核表未记”的竞态）
        st, resp = http_request("POST", base + "/admin/adapters/line_assembly/replace",
                                {"A": A2.tolist(), "B": B2.tolist(), "rank": r2})
        check("T10a 替换 line_assembly 为新秩 r=6", st == 200 and resp.get("ok")
              and resp["adapter"]["rank"] == 6 and resp["adapter"]["A_shape"] == [D, 6],
              f"HTTP {st} {resp.get('adapter', {})}")
        if st == 200:
            v2 = resp["adapter"]["version"]
            known["line_assembly"][v2] = (A2, B2)
            st, resp = http_request("GET", base + "/adapters/line_assembly")
            check("T10b 版本历史保留 v1 与新版", st == 200 and
                  {v["version"] for v in resp["adapter"]["versions"]} >= {"v1", v2}
                  and resp["adapter"]["current_version"] == v2,
                  f"versions={[v['version'] for v in resp.get('adapter', {}).get('versions', [])]}")
            f_a = [rng.normal(size=D) * 0.8 for _ in range(5)]
            st, resp = http_request("POST", base + "/infer",
                                    {"items": [{"features": f.tolist(), "adapter": "line_assembly"} for f in f_a],
                                     "mac_budget": 10**12, "weight_bytes_budget": 10**9})
            check("T10c 换版后新批次使用新版本/新秩", st == 200 and resp["versions"]["line_assembly"] == v2,
                  f"versions={resp.get('versions')}")
            if st == 200:
                verify_response("T10c 新版权重数值", st, resp, f_a, ["line_assembly"] * 5, known, W, C)

        # 秩不匹配的替换必须被拒
        bad_A = np.zeros((D, 3)); bad_B = np.zeros((5, C))
        st, resp = http_request("POST", base + "/admin/adapters/line_rework/replace",
                                {"A": bad_A.tolist(), "B": bad_B.tolist()})
        check("T10d 秩维度不一致的替换 → 400 WEIGHT_SHAPE_MISMATCH",
              st == 400 and resp.get("error", {}).get("code") == "WEIGHT_SHAPE_MISMATCH",
              f"HTTP {st} {resp.get('error', {}).get('code')}")

        # ---- 11. HTTP 并发换版交错压力：多批推理与持续换版同时进行 ----
        seen_versions: set[str] = set()
        seen_lock = threading.Lock()
        stop_replacer = threading.Event()
        replacer_versions: list[str] = []

        def http_worker(tid: int) -> list[dict]:
            out = []
            for b in range(8):
                wrng = np.random.default_rng(5000 + tid * 100 + b)
                aseq = ["line_assembly"] * 16 + ["line_packaging"] * 8
                wfeats = [wrng.normal(size=D) * 0.8 for _ in aseq]
                wbody = {"items": [{"features": f.tolist(), "adapter": a}
                                    for f, a in zip(wfeats, aseq)],
                         "mac_budget": 10**12, "weight_bytes_budget": 10**9, "strategy": "auto"}
                stt, rr = http_request("POST", base + "/infer", wbody, timeout=120)
                out.append({"tid": tid, "b": b, "status": stt, "resp": rr,
                            "feats": wfeats, "seq": aseq})
            return out

        def replacer_loop() -> None:
            k = 0
            ranks = [5, 3, 9, 4, 6, 2, 7, 1, 8, 5, 10, 3]
            while not stop_replacer.is_set():
                r = ranks[k % len(ranks)]
                rrng = np.random.default_rng(9000 + k)
                AA = (rrng.standard_normal((D, r)) * 0.25).astype(np.float64)
                BB = (rrng.standard_normal((r, C)) * 0.25).astype(np.float64)
                # 先登记到本地复核表，再发替换请求，消除竞态
                stt, rr = http_request("POST", base + "/admin/adapters/line_assembly/replace",
                                        {"A": AA.tolist(), "B": BB.tolist()}, timeout=60)
                if stt == 200:
                    vv = rr["adapter"]["version"]
                    known["line_assembly"][vv] = (AA, BB)
                    replacer_versions.append(vv)
                    with seen_lock:
                        seen_versions.add(vv)
                k += 1
                stop_replacer.wait(0.005)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(http_worker, t) for t in range(8)]
            rep_thread = threading.Thread(target=replacer_loop, daemon=True)
            rep_thread.start()
            worker_results: list[dict] = []
            for fut in futs:
                worker_results.extend(fut.result())
            stop_replacer.set()
            rep_thread.join(timeout=10)

        coherence_failures = 0
        verified = 0
        for wr in worker_results:
            rr = wr["resp"]
            if wr["status"] != 200 or not rr.get("ok"):
                coherence_failures += 1
                continue
            with seen_lock:
                seen_versions.add(rr["versions"]["line_assembly"])
            err = verify_response(
                f"T11 并发批 t{wr['tid']}b{wr['b']}", wr["status"], rr,
                wr["feats"], wr["seq"], known, W, C,
            )
            if err is not None:
                verified += 1
            else:
                coherence_failures += 1
        check("T11a 64 个并发批次全部 200 且逐批与受理版权重数值一致",
              coherence_failures == 0 and verified == len(worker_results),
              f"requests={len(worker_results)} verified={verified} failures={coherence_failures}")
        check("T11b 交错期间持续换版且响应中出现多个 assembly 版号",
              len(replacer_versions) >= 4 and len(seen_versions) >= 3,
              f"replacements={len(replacer_versions)} versions_seen={sorted(seen_versions)}")

        # ---- 12. 确定性交错：组计算进行中替换，旧批仍用旧快照 ----
        D2, C2, R1, N2 = 1024, 128, 32, 4096
        big_rng = np.random.default_rng(777)
        Wb = (big_rng.standard_normal((D2, C2)) * 0.3).astype(np.float64)
        reg2 = WeightRegistry(Wb)
        A1 = (big_rng.standard_normal((D2, R1)) * 0.2).astype(np.float64)
        B1 = (big_rng.standard_normal((R1, C2)) * 0.2).astype(np.float64)
        reg2.register_initial("big_line", A1, B1, version="v1")
        pinned1 = reg2.pin(["big_line"])
        spec_big = GroupSpec("big_line", "v1", tuple(range(N2)), N2, R1)
        plan_big = plan_batch(specs=[spec_big], d=D2, c=C2, mac_budget=None,
                              weight_bytes_budget=None, strategy_pref="fused")
        Xb = (big_rng.standard_normal((N2, D2)) * 0.1).astype(np.float64)

        group_started = threading.Event()
        group_ended = threading.Event()
        timing: dict[str, float] = {}
        box: dict[str, object] = {}

        def progress_cb(event: str, gp: GroupPlan, **info) -> None:
            if event == "group_start":
                group_started.set()
                timing["start_perf"] = time.perf_counter()
            elif event == "group_end":
                group_ended.set()
                timing["end_perf"] = time.perf_counter()

        def big_worker() -> None:
            try:
                box["exec"] = execute_batch(
                    pinned=pinned1, plan=plan_big,
                    features_by_adapter={"big_line": Xb}, total_items=N2,
                    progress=progress_cb,
                )
            except Exception as exc:  # noqa: BLE001
                box["err"] = repr(exc)

        wt = threading.Thread(target=big_worker)
        wt.start()
        if not group_started.wait(timeout=15):
            check("T12 大矩阵组启动回调", False, "超时未启动")
        time.sleep(0.005)
        alive_before_replace = wt.is_alive()
        timing["replace_perf"] = time.perf_counter()
        R2 = 16
        A2b = (big_rng.standard_normal((D2, R2)) * 0.2).astype(np.float64)
        B2b = (big_rng.standard_normal((R2, C2)) * 0.2).astype(np.float64)
        snap_new = reg2.replace("big_line", A2b, B2b, version="v2")
        wt.join(timeout=120)
        overlap_evidence = (
            alive_before_replace
            and group_ended.is_set()
            and timing.get("replace_perf", 0) < timing.get("end_perf", float("inf"))
        )
        exec_big = box.get("exec")
        if isinstance(exec_big, type(None)) or "err" in box:
            check("T12 换版交错旧批执行", False, f"box={box}")
        else:
            ref_big = Xb @ ((A1 @ B1) + Wb)
            max_err_big = float(np.max(np.abs(exec_big.logits - ref_big)))
            check("T12a 换版发生在旧批组计算期间（线程存活/结束时间晚于替换）",
                  overlap_evidence,
                  f"alive_at_replace={alive_before_replace} replace<end="
                  f"{timing.get('replace_perf', 0) < timing.get('end_perf', 0)} "
                  f"start→replace={ (timing.get('replace_perf',0)-timing.get('start_perf',0))*1000:.1f}ms")
            check("T12b 旧批仍按受理时 v1 权重评分（数值一致）且 MAC 精确",
                  max_err_big < 1e-7 and exec_big.macs == plan_big.macs
                  and plan_big.groups[0].version == "v1",
                  f"max_abs_err={max_err_big:.3e} macs={exec_big.macs} planned={plan_big.macs}")
            check("T12c 注册表当前版已是 v2 且 v1 快照保留",
                  reg2.current_version("big_line") == "v2"
                  and reg2.get("big_line", "v1").fingerprint == pinned1.adapter("big_line").fingerprint
                  and snap_new.rank == R2,
                  f"current={reg2.current_version('big_line')}")

            # 换版后的新批次必须使用 v2 / 新秩
            pinned2 = reg2.pin(["big_line"])
            n2 = 64
            X2 = (big_rng.standard_normal((n2, D2)) * 0.1).astype(np.float64)
            spec2 = GroupSpec("big_line", "v2", tuple(range(n2)), n2, R2)
            plan2 = plan_batch(specs=[spec2], d=D2, c=C2, mac_budget=None,
                               weight_bytes_budget=None, strategy_pref="fused")
            exec2 = execute_batch(pinned=pinned2, plan=plan2,
                                  features_by_adapter={"big_line": X2}, total_items=n2)
            ref2 = X2 @ ((A2b @ B2b) + Wb)
            max_err2 = float(np.max(np.abs(exec2.logits - ref2)))
            check("T12d 换秩后新批次使用 v2(r=16) 且数值一致",
                  plan2.groups[0].rank == 16 and max_err2 < 1e-8,
                  f"max_abs_err={max_err2:.3e} macs={exec2.macs}")

        # ---- 12.5 非有限值（NaN/Inf）防护、auto 同版快照路径切换与额度不足 ----
        nf_rng = np.random.default_rng(20261208)
        # 用独立版号避免与 T10/T11 换版相互干扰；结束后激活回 v1。
        ovf_version = "t15-overflow-r2"
        A_ovf = (nf_rng.normal(size=(D, 2)) * 1e200).astype(np.float64)
        B_ovf = (nf_rng.normal(size=(2, C)) * 1e200).astype(np.float64)
        check("T15-pre 替换权重本身全部有限（仅数值巨大）",
              np.isfinite(A_ovf).all() and np.isfinite(B_ovf).all())
        st, resp = http_request("POST", base + "/admin/adapters/line_rework/replace",
                                {"A": A_ovf.tolist(), "B": B_ovf.tolist(), "version": ovf_version})
        check("T15-pre 注册可溢出适配器版本", st == 200 and resp.get("ok"), f"HTTP {st} {resp.get('error', '')}")

        n_ovf = 8  # n=8/r=2 时 fused(1920) < lowrank(2144)，auto 先选 fused
        X_ovf = (nf_rng.normal(size=(n_ovf, D)) * 1e-210).astype(np.float64)
        ovf_items = [{"features": x.tolist(), "adapter": "line_rework"} for x in X_ovf]
        # 参考 lowrank 结果（恢复后的期望输出）
        ref_lr = X_ovf @ W + (X_ovf @ A_ovf) @ B_ovf
        check("T15-pre 小特征下 lowrank 全程有限而 fused 合并乘法溢出",
              np.isfinite(ref_lr).all() and not np.isfinite(A_ovf @ B_ovf).all())

        # T15a：auto 融合路径 A@B 溢出 -> 同版快照切 lowrank，整批成功、原序正确
        st, resp = http_request("POST", base + "/infer",
                                {"items": ovf_items, "strategy": "auto",
                                 "mac_budget": 10**12, "weight_bytes_budget": 65536})
        t15a_ok = (st == 200 and resp.get("ok") and resp.get("recovered") is True
                   and resp["fallback_count"] == 1)
        if t15a_ok:
            g0 = resp["groups"][0]
            ev = resp["fallback_events"][0]
            t15a_ok = (
                g0["planned_strategy"] == "fused" and g0["strategy"] == "lowrank"
                and g0["recovered"] is True
                and ev["from_strategy"] == "fused" and ev["to_strategy"] == "lowrank"
                and ev["failure_stage"] == "A@B(merge)"
                and ev["version"] == ovf_version
            )
            logits = np.asarray(resp["logits"], dtype=np.float64)
            t15a_ok = t15a_ok and logits.shape == (n_ovf, C) and np.array_equal(logits, ref_lr)
            # 失败尝试计入整批 MAC：384(失败 A@B) + 2144(重算 lowrank) = 2528
            t15a_ok = t15a_ok and resp["usage"]["macs"] == 2528
            t15a_ok = t15a_ok and resp["usage"]["failed_attempt_macs"] == 384
            t15a_ok = t15a_ok and resp["usage"]["successful_macs"] == 2144
        check("T15a auto 融合路径溢出后同版快照切 lowrank 恢复，原序 logits 正确且失败 MAC 计入",
              t15a_ok, f"HTTP {st} {json.dumps(resp, ensure_ascii=False)[:500]}")

        # T15b：显式 fused 不切换，422 结构化错误（产线/版号/环节/实际用量齐全）
        st, resp = http_request("POST", base + "/infer",
                                {"items": ovf_items, "strategy": "fused",
                                 "mac_budget": 10**12, "weight_bytes_budget": 65536})
        err = resp.get("error", {})
        det = err.get("details", {})
        fg = det.get("failed_group", {})
        t15b_ok = (
            st == 422 and err.get("code") == "NON_FINITE_RESULT"
            and fg.get("adapter") == "line_rework" and fg.get("version") == ovf_version
            and fg.get("stage") == "A@B(merge)" and fg.get("strategy") == "fused"
            and det.get("recovery", {}).get("reason") == "EXPLICIT_STRATEGY_NO_SWITCH"
            and det.get("actual_usage", {}).get("macs") == 384
            and all(k in err.get("message", "") for k in ("产线", "版号", "环节", "MAC"))
            and "logits" not in resp
        )
        check("T15b 显式 fused 不切换：422 NON_FINITE_RESULT 写明产线/版号/环节/用量且整批不出分",
              t15b_ok, f"HTTP {st} {json.dumps(resp, ensure_ascii=False)[:500]}")

        # T15c：额度不足，恢复前预检失败 -> 422，原因与预留核算明细齐全
        st, resp = http_request("POST", base + "/infer",
                                {"items": ovf_items, "strategy": "auto",
                                 "mac_budget": 1920, "weight_bytes_budget": 65536})
        err = resp.get("error", {})
        rec = err.get("details", {}).get("recovery", {})
        t15c_ok = (
            st == 422 and err.get("code") == "NON_FINITE_RESULT"
            and rec.get("reason") == "RECOVERY_MAC_BUDGET_EXCEEDED"
            and rec.get("projected_total_macs") == 2528
            and rec.get("spent_macs_including_failed_attempt") == 384
            and rec.get("retry_macs") == 2144
            and err["details"]["actual_usage"]["macs"] == 384
        )
        check("T15c 额度不足无法恢复：422 且给出失败用量/重算需求/合计超限核算",
              t15c_ok, f"HTTP {st} {json.dumps(resp, ensure_ascii=False)[:500]}")

        # T15d：预算恰好等于恢复合计（边界含等号）-> 恢复成功
        st, resp = http_request("POST", base + "/infer",
                                {"items": ovf_items, "strategy": "auto",
                                 "mac_budget": 2528, "weight_bytes_budget": 65536})
        check("T15d MAC 预算=恢复合计 2528（含失败尝试）时恢复成功且用量精确",
              st == 200 and resp.get("recovered") is True
              and resp["usage"]["macs"] == 2528 and resp["usage"]["mac_within_budget"] is True,
              f"HTTP {st} {json.dumps(resp, ensure_ascii=False)[:300]}")

        # T15e：混批——已算好的组不重算，且恢复前为其他未完成组预留预算
        # 服务端 line_assembly 可能已被 T10 换版/换秩：以 /health 的当前版号为准，
        # 再从本地 known 复核表取对应权重（T10 替换时已同步登记）。
        st_h, health_now = http_request("GET", base + "/health")
        asm_health = next(a for a in health_now["adapters"] if a["name"] == "line_assembly")
        asm_version_now = asm_health["current_version"]
        rank_as_now = asm_health["rank"]
        A_as_now, B_as_now = known["line_assembly"][asm_version_now]
        asm_fused_macs = D * rank_as_now * C + n_ovf * D * C
        asm_lowrank_macs = (n_ovf * D * C + n_ovf * D * rank_as_now
                            + n_ovf * rank_as_now * C)
        asm_min_macs = min(asm_fused_macs, asm_lowrank_macs)
        X_norm = (nf_rng.normal(size=(n_ovf, D)) * 0.8).astype(np.float64)
        mixed_items = []
        for i in range(n_ovf):  # 交错排列，检验原序回填
            mixed_items.append({"features": X_ovf[i].tolist(), "adapter": "line_rework"})
            mixed_items.append({"features": X_norm[i].tolist(), "adapter": "line_assembly"})
        ref_mixed = np.empty((2 * n_ovf, C), dtype=np.float64)
        ref_mixed[0::2] = ref_lr                                   # rework 恢复后 lowrank
        ref_mixed[1::2] = X_norm @ ((A_as_now @ B_as_now) + W)    # assembly 仍 fused
        st, resp = http_request("POST", base + "/infer",
                                {"items": mixed_items, "strategy": "auto",
                                 "mac_budget": 10**12, "weight_bytes_budget": 65536})
        t15e_ok = False
        if st == 200 and resp.get("recovered"):
            grp = {g["adapter"]: g for g in resp["groups"]}
            logits = np.asarray(resp["logits"], dtype=np.float64)
            t15e_ok = (
                np.array_equal(logits, ref_mixed)
                and grp["line_rework"]["strategy"] == "lowrank"
                and grp["line_rework"]["planned_strategy"] == "fused"
                and grp["line_assembly"]["strategy"] == "fused"
                and grp["line_assembly"]["recovered"] is False
                and grp["line_assembly"]["failed_attempts"] == []
                # 失败尝试 384 + rework 重算 2144 + assembly 未失败组实际 MAC
                and resp["usage"]["macs"] == 384 + 2144 + grp["line_assembly"]["macs_actual"]
                and resp["usage"]["weight_bytes_peak"] == D * C * 8
            )
        check("T15e 混批回退：失败组切换、已算好组不重算、原序正确、字节峰值计入完整权重",
              t15e_ok, f"HTTP {st} rank_as={rank_as_now} "
                       f"{json.dumps(resp, ensure_ascii=False)[:300]}")

        # 同混批在紧张预算下：G1 失败耗 384，重算 2144，G2 至少 asm_min_macs
        recovery_total = 384 + 2144 + asm_min_macs
        st_tight, resp_tight = http_request(
            "POST", base + "/infer",
            {"items": mixed_items, "strategy": "auto",
             "mac_budget": recovery_total - 1, "weight_bytes_budget": 65536})
        st_okb, resp_ok = http_request(
            "POST", base + "/infer",
            {"items": mixed_items, "strategy": "auto",
             "mac_budget": recovery_total, "weight_bytes_budget": 65536})
        t15f_ok = (
            st_tight == 422
            and resp_tight["error"]["details"]["recovery"]["reason"] == "RECOVERY_MAC_BUDGET_EXCEEDED"
            and resp_tight["error"]["details"]["recovery"]["remaining_groups_minimum_macs"] == asm_min_macs
            and st_okb == 200 and resp_ok.get("recovered") is True
            and resp_ok["usage"]["macs"] == 384 + 2144 + resp_ok["groups"][1]["macs_actual"]
        )
        check(f"T15f 混批额度不足：为未完成组预留 {asm_min_macs} MAC，差 1 拒绝、等值放行",
              t15f_ok, f"tight={st_tight} ok={st_okb} total={recovery_total} "
                       f"{json.dumps(resp_tight, ensure_ascii=False)[:250]}")

        # T15g：两条路径都产出非有限值（大特征，主乘溢出）-> 422，失败链含两条路径
        big_version = "t15-bigfeat"
        A_big = (nf_rng.normal(size=(D, 4)) * 0.25).astype(np.float64)
        B_big = (nf_rng.normal(size=(4, C)) * 0.25).astype(np.float64)
        st, _ = http_request("POST", base + "/admin/adapters/line_assembly/replace",
                             {"A": A_big.tolist(), "B": B_big.tolist(), "version": big_version})
        X_big = np.sign(nf_rng.normal(size=(2, D))) * 1e308
        check("T15g-pre 大特征有限但 fused/lowrank 都溢出",
              np.isfinite(X_big).all()
              and not np.isfinite(X_big @ ((A_big @ B_big) + W)).all()
              and not np.isfinite(X_big @ W + (X_big @ A_big) @ B_big).all())
        big_items = [{"features": x.tolist(), "adapter": "line_assembly"} for x in X_big]
        st, resp = http_request("POST", base + "/infer",
                                {"items": big_items, "strategy": "auto",
                                 "mac_budget": 10**12, "weight_bytes_budget": 65536})
        err = resp.get("error", {})
        chain = err.get("details", {}).get("failed_group", {}).get("failure_chain", [])
        t15g_ok = (
            st == 422 and err.get("code") == "NON_FINITE_RESULT"
            and err["details"]["recovery"]["reason"] == "ALT_PATH_ALSO_NON_FINITE"
            and len(chain) == 2 and {c["strategy"] for c in chain} == {"fused", "lowrank"}
            and err["details"]["actual_usage"]["macs"] > 0
        )
        check("T15g 两条路径均非有限：422 且失败链记录两条路径的环节，整批不出分",
              t15g_ok, f"HTTP {st} {json.dumps(resp, ensure_ascii=False)[:500]}")

        # 恢复两个适配器到 v1，避免影响后续 T13 示例客户端
        for nm in ("line_rework", "line_assembly"):
            st, _ = http_request("POST", base + f"/admin/adapters/{nm}/activate/v1")
            check(f"T15-restore {nm} 激活回 v1", st == 200)

        # T15h（引擎级，无 HTTP）：逐元素相加阶段溢出，但此前所有 GEMM 都有限
        def _find_add_overflow():
            srng = np.random.default_rng(55)
            Wl = srng.normal(size=(D, C)) * 0.6
            Al = srng.normal(size=(D, 2))
            for bsc in np.logspace(-2, 6, 200):
                Bl = srng.normal(size=(2, C)) * bsc
                for scx in np.logspace(300, 308, 400):
                    xl = srng.normal(size=D) * scx
                    q1, q2, q3 = xl @ Wl, xl @ Al, (xl @ Al) @ Bl
                    if not (np.isfinite(q1).all() and np.isfinite(q2).all()
                            and np.isfinite(q3).all()):
                        continue
                    if not np.isfinite(q1 + q3).all():
                        return Wl, Al, Bl, xl
            raise AssertionError("未找到加法阶段溢出参数")

        Wl, Al, Bl, xl = _find_add_overflow()
        reg_lr = WeightRegistry(Wl)
        reg_lr.register_initial("g_add", Al, Bl, version="v1")
        pin_lr = reg_lr.pin(["g_add"])
        spec_lr = GroupSpec("g_add", "v1", (0,), 1, 2)
        plan_lr = plan_batch(specs=[spec_lr], d=D, c=C, mac_budget=None,
                             weight_bytes_budget=None, strategy_pref="lowrank")
        try:
            execute_batch(pinned=pin_lr, plan=plan_lr,
                          features_by_adapter={"g_add": xl[None, :]}, total_items=1)
            t15h_ok = False
        except NonFiniteResultError as exc:
            t15h_ok = exc.stage == "XW+=(XA)B(elementwise_add)" and exc.strategy == "lowrank"
        check("T15h 逐元素相加产出非有限值时立即停止该路径（GEMM 均有限）", t15h_ok)

        # T15i（引擎级）：auto 恢复预检的字节闸门——lowrank 失败后 fused 备选被字节预算挡住
        gate_rng = np.random.default_rng(31337)
        Wg = gate_rng.normal(size=(D, C)) * 0.6
        # 让 lowrank 在 X@W 即溢出（极大特征）；fused 备选需要物化完整权重（1536 字节）
        Ag = gate_rng.normal(size=(D, 2)) * 0.25
        Bg = gate_rng.normal(size=(2, C)) * 0.25
        reg_g = WeightRegistry(Wg)
        reg_g.register_initial("g_gate", Ag, Bg, version="v1")
        pin_g = reg_g.pin(["g_gate"])
        xg = np.sign(gate_rng.normal(size=(1, D))) * 1e308  # n=1 -> auto 选 lowrank
        spec_g = GroupSpec("g_gate", "v1", (0,), 1, 2)
        # 字节预算 1024 < fused 所需 1536
        plan_g = plan_batch(specs=[spec_g], d=D, c=C, mac_budget=10**12,
                            weight_bytes_budget=1024, strategy_pref="auto")
        try:
            execute_batch_auto(pinned=pin_g, plan=plan_g,
                               features_by_adapter={"g_gate": xg}, total_items=1,
                               mac_budget=10**12, weight_bytes_budget=1024)
            t15i_ok = False
        except NonFiniteResultError as exc:
            t15i_ok = exc.recovery["reason"] == "WEIGHT_BYTE_GATE_BLOCKS_FUSED"
        check("T15i auto 恢复的字节闸门：备选 fused 超字节预算时不切换并结构化报错", t15i_ok)

        # T15j：非有限结果返回 422 而非 500（兜底 INTERNAL_ERROR 不再被触发）
        st, resp = http_request("POST", base + "/infer",
                                {"items": big_items, "strategy": "lowrank",
                                 "mac_budget": 10**12})
        check("T15j 非有限结果返回 422（不是 500 INTERNAL_ERROR）",
              st == 422 and resp.get("error", {}).get("code") == "NON_FINITE_RESULT",
              f"HTTP {st}")
        st, _ = http_request("POST", base + "/admin/adapters/line_assembly/activate/v1")

        # ---- 13. 零依赖示例客户端（用系统 /usr/bin/python3，证明不依赖第三方）----
        client = ROOT / "examples" / "client.py"
        proc = subprocess.run(["/usr/bin/python3", str(client), "--base-url", base],
                              capture_output=True, text=True, timeout=120)
        check("T13a examples/client.py 默认示例（系统 python3）退出 0",
              proc.returncode == 0 and "CLIENT_OK infer" in proc.stdout,
              (proc.stdout[-400:] + proc.stderr[-400:]).replace("\n", " | ")[:600])

        proc = subprocess.run(["/usr/bin/python3", str(client), "--base-url", base, "--budget-demo"],
                              capture_output=True, text=True, timeout=120)
        check("T13b client --budget-demo 两项额度演示符合预期",
              proc.returncode == 0 and "CLIENT_OK budget" in proc.stdout,
              (proc.stdout[-500:] + proc.stderr[-300:]).replace("\n", " | ")[:700])

        # ---- 14. Docker Compose / Dockerfile 静态核对（本沙箱无 docker 守护进程）----
        try:
            compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
            svc = compose.get("services", {}).get("qc-lora-infer", {})
            df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
            check("T14a docker-compose.yml 定义 qc-lora-infer 服务、端口与健康检查",
                  svc.get("build", {}).get("dockerfile") == "Dockerfile"
                  and "8000:8000" in svc.get("ports", [])
                  and "healthcheck" in svc,
                  json.dumps({k: svc.get(k) for k in ("ports", "healthcheck")}, ensure_ascii=False)[:300])
            check("T14b Dockerfile 使用 python:3.11-slim 并以 uvicorn app.api:app 启动",
                  "python:3.11-slim" in df and "uvicorn" in df and "app.api:app" in df, "")
            check("T14c requirements.txt 与 lock 存在且含 numpy/fastapi/uvicorn",
                  (ROOT / "requirements.txt").is_file() and (ROOT / "requirements.lock").is_file()
                  and "numpy==" in (ROOT / "requirements.txt").read_text()
                  and "fastapi==" in (ROOT / "requirements.txt").read_text(), "")
        except Exception as exc:  # noqa: BLE001
            check("T14 Docker 清单静态核对", False, repr(exc))

    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        if server_log is not None:
            server_log.close()

    elapsed = time.time() - started_at
    all_ok = all(c["ok"] for c in CHECKS)
    report = {
        "ok": all_ok,
        "elapsed_s": round(elapsed, 2),
        "total": len(CHECKS),
        "passed": sum(1 for c in CHECKS if c["ok"]),
        "failed": sum(1 for c in CHECKS if not c["ok"]),
        "checks": CHECKS,
    }
    (REPORTS / "selfcheck_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + "=" * 78)
    print(f"SELFCHECK {'PASS' if all_ok else 'FAIL'}  "
          f"({report['passed']}/{report['total']} checks, {elapsed:.1f}s)")
    print(f"结构化报告：{REPORTS / 'selfcheck_result.json'}")
    if not all_ok:
        print("失败项：")
        for c in CHECKS:
            if not c["ok"]:
                print(f"  - {c['name']}: {c['detail'][:300]}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
