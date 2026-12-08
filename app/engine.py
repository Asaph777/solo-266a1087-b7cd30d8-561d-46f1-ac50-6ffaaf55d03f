"""NumPy 混批评分执行器。

执行严格使用受理时钉住的 :class:`~app.weights.PinnedWeights`，
与换版操作完全隔离。所有密集乘加通过 :class:`MacLedger.gemm` 执行并按
``m×k×n`` 计数；fused 路径物化的完整中间权重由 :class:`BytePeakLedger`
登记峰值。输出按请求原始顺序回填。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .costs import BatchPlan, GroupPlan
from .weights import PinnedWeights

ProgressCallback = Callable[..., None]


class MacLedger:
    """对实际执行的每次密集矩阵乘按 m×k×n 精确计数。"""

    def __init__(self) -> None:
        self.macs: int = 0
        self.events: list[dict[str, Any]] = []

    def gemm(self, a: np.ndarray, b: np.ndarray, label: str) -> np.ndarray:
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"{label}: 矩阵乘要求二维输入，得到 {a.shape} @ {b.shape}")
        m, k = a.shape
        k2, n = b.shape
        if k != k2:
            raise ValueError(f"{label}: 维度不匹配 {a.shape} @ {b.shape}")
        count = int(m) * int(k) * int(n)
        self.macs += count
        self.events.append(
            {"op": "gemm", "label": label, "m": m, "k": k, "n": n, "macs": count}
        )
        return np.matmul(a, b)


class BytePeakLedger:
    """登记“额外完整权重矩阵”的驻留字节，记录批内峰值。"""

    def __init__(self) -> None:
        self.current_bytes: int = 0
        self.peak_bytes: int = 0
        self.allocations: list[dict[str, Any]] = []

    def alloc(self, label: str, nbytes: int) -> None:
        self.current_bytes += nbytes
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)
        self.allocations.append({"label": label, "nbytes": nbytes, "at_peak": self.peak_bytes})

    def free(self, label: str, nbytes: int) -> None:
        self.current_bytes -= nbytes
        self.allocations.append({"label": label, "free": True, "nbytes": nbytes})


@dataclass
class GroupExecution:
    adapter: str
    version: str
    strategy: str
    n: int
    macs: int
    weight_bytes_peak: int
    elapsed_ms: float


@dataclass
class BatchExecution:
    logits: np.ndarray
    macs: int
    weight_bytes_peak: int
    gemm_events: list[dict[str, Any]] = field(default_factory=list)
    groups: list[GroupExecution] = field(default_factory=list)
    elapsed_ms: float = 0.0


def execute_batch(
    *,
    pinned: PinnedWeights,
    plan: BatchPlan,
    features_by_adapter: dict[str, np.ndarray],
    total_items: int,
    progress: ProgressCallback | None = None,
) -> BatchExecution:
    """按规划执行整批评分。

    Parameters
    ----------
    pinned:
        受理时钉住的整套权重（W + 各适配器快照）。
    plan:
        基于同一套快照维度/版号做出的可行规划。
    features_by_adapter:
        每个适配器组的特征矩阵 ``(n_g, d)``，行顺序与
        :class:`GroupPlan.indices` 一致（即请求中出现的相对顺序）。
    total_items:
        原始请求条数，用于分配原序输出矩阵。
    progress:
        可选回调 ``progress(event, group_plan, **info)``，事件为
        ``group_start`` / ``group_end``，供交错测试在组计算期间插入换版。
    """
    d, c = pinned.d, pinned.c
    out = np.empty((total_items, c), dtype=np.float64)
    mac_ledger = MacLedger()
    byte_ledger = BytePeakLedger()
    group_execs: list[GroupExecution] = []
    batch_start = time.perf_counter()

    for gp in plan.groups:
        xg = features_by_adapter[gp.adapter]
        if xg.shape != (gp.n, d):
            raise ValueError(
                f"组 {gp.adapter} 特征形状 {xg.shape} 与规划 ({gp.n}, {d}) 不一致"
            )
        snap = pinned.adapter(gp.adapter)
        if snap.version != gp.version:
            # 规划与执行必须是受理时同一套权重；这是内部不变量。
            raise RuntimeError(
                f"组 {gp.adapter} 版号不一致：规划={gp.version}，钉住={snap.version}"
            )

        group_macs_before = mac_ledger.macs
        group_start = time.perf_counter()
        if progress is not None:
            progress("group_start", gp)

        try:
            if gp.strategy == "fused":
                # X(W+AB)：先算合并乘法 AB（d×r @ r×c → d×c）。
                merged = mac_ledger.gemm(snap.A, snap.B, f"{gp.adapter}:A@B(merge)")
                # AB 本身就是“中间完整权重矩阵”；原地加上共享 W 后它即
                # W+AB，复用同一块 d×c 存储，不产生第二份完整权重。
                byte_ledger.alloc(f"{gp.adapter}:AB->W+AB", int(merged.nbytes))
                merged += pinned.W  # 仅修改本批新分配的 merged，绝不触碰共享 W
                # 主乘 X @ (W+AB)。
                y = mac_ledger.gemm(xg, merged, f"{gp.adapter}:X@(W+AB)")
                idx = np.asarray(gp.indices, dtype=np.intp)
                out[idx, :] = y
                byte_ledger.free(f"{gp.adapter}:AB->W+AB", int(merged.nbytes))
                del merged, y
            elif gp.strategy == "lowrank":
                # XW + (XA)B：不物化 d×c 完整附加权重。
                y = mac_ledger.gemm(xg, pinned.W, f"{gp.adapter}:X@W")
                xa = mac_ledger.gemm(xg, snap.A, f"{gp.adapter}:X@A")
                y += mac_ledger.gemm(xa, snap.B, f"{gp.adapter}:(X@A)@B")
                idx = np.asarray(gp.indices, dtype=np.intp)
                out[idx, :] = y
                del xa, y
            else:  # pragma: no cover - 规划器保证不会发生
                raise ValueError(f"未知计算策略：{gp.strategy}")
        finally:
            if progress is not None:
                progress(
                    "group_end",
                    gp,
                    macs=mac_ledger.macs - group_macs_before,
                    elapsed_ms=(time.perf_counter() - group_start) * 1000.0,
                )

        group_execs.append(
            GroupExecution(
                adapter=gp.adapter,
                version=gp.version,
                strategy=gp.strategy,
                n=gp.n,
                macs=mac_ledger.macs - group_macs_before,
                weight_bytes_peak=gp.weight_bytes_peak,
                elapsed_ms=(time.perf_counter() - group_start) * 1000.0,
            )
        )

    return BatchExecution(
        logits=out,
        macs=mac_ledger.macs,
        weight_bytes_peak=byte_ledger.peak_bytes,
        gemm_events=mac_ledger.events,
        groups=group_execs,
        elapsed_ms=(time.perf_counter() - batch_start) * 1000.0,
    )
