"""FastAPI 应用：混批推理 + 适配器运行时换版。

启动（本地）::

    uvicorn app.api:app --host 0.0.0.0 --port 8000

Docker Compose 启动见仓库根目录 ``docker-compose.yml``。

并发模型
--------
推理与换版端点都定义为普通 ``def``，FastAPI/Starlette 会把它们放到
线程池执行，因此 NumPy 计算期间事件循环不被阻塞，换版请求可以与在途
批次真正交错。每个请求在受理时解析并钉住适配器快照，核算与评分使用
同一套权重。
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .config import (
    ADAPTER_KEYS,
    BYTE_BUDGET_KEYS,
    FEATURE_KEYS,
    HOST,
    MAC_BUDGET_KEYS,
    ITEMSIZE_FLOAT64,
    ITEM_KEYS,
    PORT,
    STRATEGY_AUTO,
    STRATEGY_FUSED,
    STRATEGY_LOWRANK,
    STRATEGY_KEYS,
    VALID_STRATEGIES,
    WEIGHTS_DIR,
)
from .costs import GroupSpec, plan_batch
from .engine import execute_batch
from .errors import (
    AdapterNotFound,
    FeatureInvalid,
    QcError,
    RequestParseError,
    WeightShapeError,
)
from .weights import WeightRegistry, load_registry

# 进程启动时加载一次本地 float64 样例权重；换版只改内存中的版本表。
registry: WeightRegistry = load_registry(WEIGHTS_DIR)

app = FastAPI(
    title="质检线 LoRA 混批推理服务",
    version=__version__,
    description=(
        "共享线性分类底座 W + 每条质检线独立 LoRA A/B；FastAPI + NumPy 混批推理，"
        "支持 MAC 与额外完整权重字节峰值双预算规划、运行中换版（含换秩）与原序 logits。"
    ),
)


# ---------------------------------------------------------------------------
# 错误处理
# ---------------------------------------------------------------------------
@app.exception_handler(QcError)
async def qc_error_handler(_request: Any, exc: QcError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content={"ok": False, "error": {"code": exc.code, "message": exc.message, "details": exc.details}},
    )


logger = logging.getLogger("qc-lora")


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    # 兜底：任何未预期错误都返回结构化 JSON，并把堆栈写入服务日志。
    logger.exception("unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "error": {"code": "INTERNAL_ERROR", "message": f"服务内部错误：{exc}"},
        },
    )


# ---------------------------------------------------------------------------
# 解析辅助
# ---------------------------------------------------------------------------
def _pick(obj: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in obj and obj[key] is not None:
            return obj[key]
    return default


def _parse_budget(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RequestParseError(f"{field_name} 必须是非负整数，收到布尔值 {value!r}")
    if isinstance(value, int):
        ivalue = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        ivalue = int(value)
    elif isinstance(value, str):
        try:
            ivalue = int(value.strip())
        except ValueError as exc:
            raise RequestParseError(f"{field_name} 必须是整数，收到 {value!r}") from exc
    else:
        raise RequestParseError(f"{field_name} 必须是非负整数，收到 {value!r}")
    if ivalue < 0:
        raise RequestParseError(f"{field_name} 不能为负数，收到 {ivalue}")
    return ivalue


def _parse_strategy(value: Any) -> str:
    if value is None:
        return STRATEGY_AUTO
    if not isinstance(value, str):
        raise RequestParseError(f"strategy 必须是字符串，收到 {value!r}")
    s = value.strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "auto": STRATEGY_AUTO,
        "automatic": STRATEGY_AUTO,
        "自动": STRATEGY_AUTO,
        "fused": STRATEGY_FUSED,
        "fusion": STRATEGY_FUSED,
        "merge": STRATEGY_FUSED,
        "merged": STRATEGY_FUSED,
        "融合": STRATEGY_FUSED,
        "合并": STRATEGY_FUSED,
        "w+ab": STRATEGY_FUSED,
        "wxab": STRATEGY_FUSED,
        "x(w+ab)": STRATEGY_FUSED,
        "lowrank": STRATEGY_LOWRANK,
        "lora": STRATEGY_LOWRANK,
        "low": STRATEGY_LOWRANK,
        "低秩": STRATEGY_LOWRANK,
        "低秩路径": STRATEGY_LOWRANK,
        "xw+(xa)b": STRATEGY_LOWRANK,
        "xw+xab": STRATEGY_LOWRANK,
    }
    if s in aliases:
        return aliases[s]
    if value in VALID_STRATEGIES:
        return value
    raise RequestParseError(
        f"strategy 取值 {value!r} 不合法，可选：auto / fused(X(W+AB)) / lowrank(XW+(XA)B)"
    )


def _parse_items(body: dict[str, Any], d: int) -> list[dict[str, Any]]:
    raw_items = _pick(body, ITEM_KEYS)
    if not isinstance(raw_items, list) or not raw_items:
        raise RequestParseError(
            "请求必须包含非空 items 列表，每项为 {'features': [...], 'adapter': '适配器名'}；"
            f"兼容字段名：{list(ITEM_KEYS)}"
        )
    parsed: list[dict[str, Any]] = []
    for i, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise RequestParseError(f"items[{i}] 必须是对象，收到 {type(item).__name__}")
        adapter = _pick(item, ADAPTER_KEYS)
        if not isinstance(adapter, str) or not adapter.strip():
            raise FeatureInvalid(
                f"items[{i}] 缺少适配器名（字段 adapter，兼容 {list(ADAPTER_KEYS)}）"
            )
        adapter = adapter.strip()
        raw_feat = _pick(item, FEATURE_KEYS)
        if not isinstance(raw_feat, (list, tuple)):
            raise FeatureInvalid(
                f"items[{i}]（adapter={adapter!r}）缺少特征向量列表 features"
            )
        try:
            feat = np.asarray(raw_feat, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise FeatureInvalid(f"items[{i}] 特征无法转为 float64：{exc}") from exc
        if feat.ndim != 1 or feat.shape[0] != d:
            raise FeatureInvalid(
                f"items[{i}]（adapter={adapter!r}）特征长度应为 d={d}，"
                f"收到形状 {feat.shape}（长度 {feat.shape[0] if feat.ndim == 1 else '?'}）"
            )
        if not np.all(np.isfinite(feat)):
            raise FeatureInvalid(f"items[{i}]（adapter={adapter!r}）特征含 NaN/Inf")
        parsed.append({"index": i, "adapter": adapter, "features": feat})
    return parsed


def _parse_factor_matrix(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)):
        raise RequestParseError(f"替换适配器需要二维数组字段 {name}（嵌套 list）")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RequestParseError(f"{name} 无法转为 float64 矩阵：{exc}") from exc
    if arr.ndim != 2:
        raise WeightShapeError(f"{name} 必须是二维矩阵，收到形状 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise WeightShapeError(f"{name} 含 NaN/Inf")
    return arr


# ---------------------------------------------------------------------------
# 核心处理（便于自测直接调用）
# ---------------------------------------------------------------------------
def handle_infer(body: dict[str, Any], reg: WeightRegistry = registry) -> dict[str, Any]:
    """受理一批推理请求：解析 → 钉版 → 预算规划 → NumPy 评分 → 组装响应。"""
    if not isinstance(body, dict):
        raise RequestParseError("请求体必须是 JSON 对象")

    items = _parse_items(body, reg.d)
    mac_budget = _parse_budget(_pick(body, MAC_BUDGET_KEYS), "mac_budget")
    byte_budget = _parse_budget(_pick(body, BYTE_BUDGET_KEYS), "weight_bytes_budget")
    strategy_pref = _parse_strategy(_pick(body, STRATEGY_KEYS))

    adapter_names = [it["adapter"] for it in items]

    # 受理时刻钉住本批全部适配器的当前版本——之后的换版与本批无关。
    pinned = reg.pin(adapter_names)

    # 按适配器合批，同时保留每个组在原请求中的下标顺序。
    order: list[str] = []
    index_map: dict[str, list[int]] = {}
    feature_map: dict[str, list[np.ndarray]] = {}
    for it in items:
        name = it["adapter"]
        if name not in index_map:
            index_map[name] = []
            feature_map[name] = []
            order.append(name)
        index_map[name].append(it["index"])
        feature_map[name].append(it["features"])

    specs: list[GroupSpec] = []
    features_by_adapter: dict[str, np.ndarray] = {}
    for name in order:
        snap = pinned.adapter(name)  # 若名称不存在会抛 AdapterNotFound
        indices = tuple(index_map[name])
        specs.append(
            GroupSpec(
                adapter=name,
                version=snap.version,
                indices=indices,
                n=len(indices),
                rank=snap.rank,
            )
        )
        features_by_adapter[name] = np.stack(feature_map[name], axis=0)

    # 预算核算与策略搜索：不满足就在推理前抛出 BudgetInfeasible。
    plan = plan_batch(
        specs=specs,
        d=reg.d,
        c=reg.c,
        mac_budget=mac_budget,
        weight_bytes_budget=byte_budget,
        strategy_pref=strategy_pref,
    )

    # 评分使用与核算完全相同的钉住权重和规划方案。
    execution = execute_batch(
        pinned=pinned,
        plan=plan,
        features_by_adapter=features_by_adapter,
        total_items=len(items),
    )

    versions = {name: pinned.adapter(name).version for name in order}
    item_versions = [versions[it["adapter"]] for it in items]

    group_actual = {g.adapter: g for g in execution.groups}
    groups_out = []
    for gp in plan.groups:
        actual = group_actual[gp.adapter]
        groups_out.append(
            {
                **gp.to_dict(),
                "macs_actual": actual.macs,
                "elapsed_ms": round(actual.elapsed_ms, 4),
                "weight_bytes_peak_actual": actual.weight_bytes_peak,
            }
        )

    return {
        "ok": True,
        "service": "qc-lora-batch",
        "logits": execution.logits.tolist(),  # 已按原始请求顺序回填
        "item_count": len(items),
        "logit_dim": reg.c,
        "dtype": "float64",
        "base_version": pinned.base_version,
        "versions": versions,
        # 常见别名，方便不同调用方读取版号与实际用量。
        "adapter_versions": versions,
        "item_versions": item_versions,
        "macs": execution.macs,
        "weight_bytes_peak": execution.weight_bytes_peak,
        "usage": {
            "macs": execution.macs,
            "mac_count": execution.macs,
            "mac": execution.macs,
            "mac_budget": mac_budget,
            "mac_within_budget": mac_budget is None or execution.macs <= mac_budget,
            "weight_bytes_peak": execution.weight_bytes_peak,
            "bytes_peak": execution.weight_bytes_peak,
            "weight_bytes": execution.weight_bytes_peak,
            "weight_bytes_budget": byte_budget,
            "weight_bytes_within_budget": byte_budget is None
            or execution.weight_bytes_peak <= byte_budget,
            "gemm_count": len(execution.gemm_events),
            "elapsed_ms": round(execution.elapsed_ms, 4),
            "float64_bytes_per_element": ITEMSIZE_FLOAT64,
        },
        "groups": groups_out,
        "plan": plan.to_dict(),
        "served_at": time.time(),
    }


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "qc-lora-batch",
        "version": __version__,
        "time": time.time(),
        "base": {
            "version": registry.base_version,
            "shape": [registry.d, registry.c],
            "dtype": "float64",
        },
        "adapters": registry.list_adapters(),
    }


@app.get("/adapters")
def get_adapters() -> dict[str, Any]:
    return {"ok": True, "base": registry.base_version, "adapters": registry.list_adapters()}


@app.get("/adapters/{name}")
def get_adapter(name: str) -> dict[str, Any]:
    return {"ok": True, "adapter": registry.adapter_detail(name)}


def _replace_adapter(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RequestParseError("替换请求体必须是 JSON 对象，包含 A 与 B 两个二维数组")
    A = _parse_factor_matrix(payload.get("A"), "A")
    B = _parse_factor_matrix(payload.get("B"), "B")
    explicit_rank = payload.get("rank")
    if explicit_rank is not None:
        if isinstance(explicit_rank, bool) or not isinstance(explicit_rank, int):
            raise RequestParseError(f"rank 必须是整数，收到 {explicit_rank!r}")
        if explicit_rank != A.shape[1] or explicit_rank != B.shape[0]:
            raise WeightShapeError(
                f"请求 rank={explicit_rank} 与 A.shape={A.shape} / B.shape={B.shape} "
                "推导的秩不一致"
            )
    version = payload.get("version")
    if version is not None and not isinstance(version, str):
        raise RequestParseError("version 必须是字符串")
    snap = registry.replace(name=name, A=A, B=B, version=version)
    return {
        "ok": True,
        "message": f"适配器 {name} 已替换为版本 {snap.version}（秩 r={snap.rank}，float64）；"
        "新请求立即生效，在途批次继续使用受理时的旧版本。",
        "adapter": snap.summary(),
        "current": registry.adapter_detail(name),
    }


@app.post("/admin/adapters/{name}/replace")
@app.post("/adapters/{name}/replace")
def replace_adapter(name: str, payload: dict = Body(...)) -> dict[str, Any]:
    return _replace_adapter(name, payload)


@app.post("/infer")
@app.post("/api/v1/infer")
@app.post("/v1/infer")
@app.post("/score")
@app.post("/predict")
def infer(payload: dict = Body(...)) -> dict[str, Any]:
    return handle_infer(payload, registry)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "qc-lora-batch",
        "docs": "/docs",
        "health": "/health",
        "infer": "POST /infer",
        "replace": "POST /admin/adapters/{name}/replace",
        "host": HOST,
        "port": PORT,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host=HOST, port=PORT, reload=False)
