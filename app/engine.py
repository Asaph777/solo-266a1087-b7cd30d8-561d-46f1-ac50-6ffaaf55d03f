"""NumPy 混批评分执行器。

执行严格使用受理时钉住的 :class:`~app.weights.PinnedWeights`，
与换版操作完全隔离。所有密集乘加通过 :class:`MacLedger.gemm` 执行并按
``m×k×n`` 计数；fused 路径物化的完整中间权重由 :class:`BytePeakLedger`
登记峰值。输出按请求原始顺序回填。

非有限值防护（本模块的关键约定）
--------------------------------
即便输入特征与 W/A/B 权重全部是有限值，float64 计算仍可能溢出（例如
``A@B`` 或 ``X@(W+AB)`` 超过 ~1.8e308）或相消产生 NaN。因此：

* 每次密集矩阵乘（GEMM）之后、每次逐元素相加（含 fused 的 ``AB += W``
  与 lowrank 的 ``y += (XA)B``）之后，立即做 ``np.isfinite`` 检查；
* 一旦发现非有限值，立刻 :class:`NonFiniteResultError` 终止**当前组的
  当前路径**——该路径不再继续后续算子，已完成的 GEMM 仍如实计入 MAC，
  已物化的完整权重字节峰值也已登记；
* 调用方（auto 规划的恢复编排）可在预算允许时，用**受理时钉住的同一版
  快照**把该组改走另一条路径重算；已经算好的组不会重算。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

# 非有限值由本模块在每次 GEMM/相加后用 np.isfinite 显式检测并结构化处理，
# 因此在进程范围内屏蔽溢出/无效运算的 RuntimeWarning（可恢复的溢出是预期
# 路径，不应把警告刷进服务日志）。
np.seterr(over="ignore", invalid="ignore")

from .costs import (
    BatchPlan,
    GroupPlan,
    fused_macs,
    full_weight_bytes,
    lowrank_macs,
)
from .weights import PinnedWeights

ProgressCallback = Callable[..., None]

# 策略常量（与 app.config 保持一致；本模块不直接 import config 以减少耦合）。
STRATEGY_FUSED = "fused"
STRATEGY_LOWRANK = "lowrank"


class NonFiniteResultError(RuntimeError):
    """某次 GEMM 或逐元素相加产出了非有限值，当前路径必须立即停止。

    异常在引擎层抛出（不携带 HTTP 语义），由 API 层转成结构化的
    :class:`~app.errors.NonFiniteComputation`（HTTP 422）。
    """

    def __init__(
        self,
        *,
        adapter: str,
        version: str,
        stage: str,
        strategy: str,
        detail: str,
        macs_at_failure: int,
        weight_bytes_peak_at_failure: int,
        group_index: int,
    ) -> None:
        super().__init__(
            f"适配器 {adapter} 版本 {version} 在 {strategy} 路径的环节 {stage} "
            f"产出非有限值（NaN/Inf）：{detail}"
        )
        self.adapter = adapter
        self.version = version
        self.stage = stage
        self.strategy = strategy
        self.detail = detail
        self.macs_at_failure = macs_at_failure
        self.weight_bytes_peak_at_failure = weight_bytes_peak_at_failure
        self.group_index = group_index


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
    # 最终出分路径；与规划策略不同说明发生过 auto 同版快照路径切换。
    planned_strategy: str | None = None
    # 失败尝试的核算（每个失败尝试一条），用于把“失败也计入用量”如实回传。
    failed_attempts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FallbackEvent:
    """一次 auto 同版快照路径切换（重算）记录。"""

    adapter: str
    version: str
    group_index: int
    from_strategy: str
    to_strategy: str
    failure_stage: str
    failure_detail: str
    failed_attempt_macs: int
    failed_attempt_weight_bytes_peak: int
    retry_macs: int
    retry_weight_bytes_peak: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "version": self.version,
            "group_index": self.group_index,
            "from_strategy": self.from_strategy,
            "to_strategy": self.to_strategy,
            "failure_stage": self.failure_stage,
            "failure_detail": self.failure_detail,
            "failed_attempt_macs": self.failed_attempt_macs,
            "failed_attempt_weight_bytes_peak": self.failed_attempt_weight_bytes_peak,
            "retry_macs": self.retry_macs,
            "retry_weight_bytes_peak": self.retry_weight_bytes_peak,
            "reason": self.reason,
        }


@dataclass
class BatchExecution:
    logits: np.ndarray
    macs: int
    weight_bytes_peak: int
    gemm_events: list[dict[str, Any]] = field(default_factory=list)
    groups: list[GroupExecution] = field(default_factory=list)
    elapsed_ms: float = 0.0
    fallback_events: list[FallbackEvent] = field(default_factory=list)

    @property
    def fallback_count(self) -> int:
        return len(self.fallback_events)


def _assert_finite(arr: np.ndarray, *, adapter: str, version: str,
                   stage: str, strategy: str) -> None:
    """矩阵乘或相加后的非有限值闸门：发现 NaN/Inf 立即抛出。"""
    if not np.all(np.isfinite(arr)):
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise NonFiniteResultError(
            adapter=adapter,
            version=version,
            stage=stage,
            strategy=strategy,
            detail=(
                f"结果数组 shape={tuple(arr.shape)} 含非有限值："
                f"NaN {n_nan} 个、±Inf {n_inf} 个"
            ),
            # 台账字段由调用方在捕获处补全（这里拿不到 ledger 引用）。
            macs_at_failure=-1,
            weight_bytes_peak_at_failure=-1,
            group_index=-1,
        )


class BatchExecutor:
    """有状态的整批执行器：逐组执行、支持单组换路径重算且不重算已完成组。

    台账（MAC、字节峰值、GEMM 事件、已回填 logits）在整个生命周期内持续
    累积，因此失败尝试的用量会被保留，重算只新增重算组的用量。
    """

    def __init__(
        self,
        *,
        pinned: PinnedWeights,
        total_items: int,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.pinned = pinned
        self.d, self.c = pinned.d, pinned.c
        self.out = np.empty((total_items, self.c), dtype=np.float64)
        self.mac_ledger = MacLedger()
        self.byte_ledger = BytePeakLedger()
        self.progress = progress
        self.group_execs: list[GroupExecution] = []
        self.fallback_events: list[FallbackEvent] = []
        self.started_at = time.perf_counter()

    # -------------------------------------------------------------- 单组执行
    def _run_fused(self, gp: GroupPlan, xg: np.ndarray, snap) -> None:
        label = f"{gp.adapter}:A@B(merge)"
        merged = self.mac_ledger.gemm(snap.A, snap.B, label)
        # 合并乘法结果先过有限闸门：AB 已溢出就不必再物化/相加/主乘。
        self._check_finite(merged, gp, "A@B(merge)")
        # AB 本身就是“中间完整权重矩阵”；先登记字节（峰值在此时生效），
        # 再做原地相加。即便相加后发现非有限值，峰值也已如实计入。
        nbytes = int(merged.nbytes)
        self.byte_ledger.alloc(f"{gp.adapter}:AB->W+AB", nbytes)
        try:
            merged += self.pinned.W  # 只改本批新分配的 merged，绝不触碰共享 W
            self._check_finite(merged, gp, "AB+=W(elementwise_add)")
            y = self.mac_ledger.gemm(xg, merged, f"{gp.adapter}:X@(W+AB)")
            self._check_finite(y, gp, "X@(W+AB)")
            idx = np.asarray(gp.indices, dtype=np.intp)
            self.out[idx, :] = y
        finally:
            self.byte_ledger.free(f"{gp.adapter}:AB->W+AB", nbytes)

    def _run_lowrank(self, gp: GroupPlan, xg: np.ndarray, snap) -> None:
        y = self.mac_ledger.gemm(xg, self.pinned.W, f"{gp.adapter}:X@W")
        self._check_finite(y, gp, "X@W")
        xa = self.mac_ledger.gemm(xg, snap.A, f"{gp.adapter}:X@A")
        self._check_finite(xa, gp, "X@A")
        xab = self.mac_ledger.gemm(xa, snap.B, f"{gp.adapter}:(X@A)@B")
        self._check_finite(xab, gp, "(X@A)@B")
        y += xab  # 逐元素相加：同样可能溢出/NaN，必须再过一次闸门。
        self._check_finite(y, gp, "XW+=(XA)B(elementwise_add)")
        idx = np.asarray(gp.indices, dtype=np.intp)
        self.out[idx, :] = y

    def _check_finite(self, arr: np.ndarray, gp: GroupPlan, stage: str) -> None:
        try:
            _assert_finite(
                arr,
                adapter=gp.adapter,
                version=gp.version,
                stage=stage,
                strategy=gp.strategy,
            )
        except NonFiniteResultError as exc:
            # 补上台账快照与组序号，便于上层核算与结构化错误回传。
            exc.macs_at_failure = self.mac_ledger.macs
            exc.weight_bytes_peak_at_failure = self.byte_ledger.peak_bytes
            exc.group_index = len(self.group_execs)
            raise

    def run_group(self, gp: GroupPlan, xg: np.ndarray, *, attempt: int = 0) -> GroupExecution:
        """执行单个组的当前 ``gp.strategy`` 路径。

        成功时回填原序 logits 并返回 :class:`GroupExecution`；非有限值时
        抛 :class:`NonFiniteResultError`，该组未回填、台账保留失败尝试用量。
        """
        if xg.shape != (gp.n, self.d):
            raise ValueError(
                f"组 {gp.adapter} 特征形状 {xg.shape} 与规划 ({gp.n}, {self.d}) 不一致"
            )
        snap = self.pinned.adapter(gp.adapter)
        if snap.version != gp.version:
            # 规划与执行必须是受理时同一套权重；这是内部不变量。
            raise RuntimeError(
                f"组 {gp.adapter} 版号不一致：规划={gp.version}，钉住={snap.version}"
            )

        group_macs_before = self.mac_ledger.macs
        group_start = time.perf_counter()
        if self.progress is not None:
            self.progress("group_start", gp, attempt=attempt)
        try:
            if gp.strategy == STRATEGY_FUSED:
                self._run_fused(gp, xg, snap)
            elif gp.strategy == STRATEGY_LOWRANK:
                self._run_lowrank(gp, xg, snap)
            else:  # pragma: no cover - 规划器保证不会发生
                raise ValueError(f"未知计算策略：{gp.strategy}")
        except NonFiniteResultError:
            if self.progress is not None:
                self.progress(
                    "group_end",
                    gp,
                    attempt=attempt,
                    ok=False,
                    macs=self.mac_ledger.macs - group_macs_before,
                    elapsed_ms=(time.perf_counter() - group_start) * 1000.0,
                )
            raise
        elapsed_ms = (time.perf_counter() - group_start) * 1000.0
        if self.progress is not None:
            self.progress(
                "group_end",
                gp,
                attempt=attempt,
                ok=True,
                macs=self.mac_ledger.macs - group_macs_before,
                elapsed_ms=elapsed_ms,
            )

        ge = GroupExecution(
            adapter=gp.adapter,
            version=gp.version,
            strategy=gp.strategy,
            n=gp.n,
            macs=self.mac_ledger.macs - group_macs_before,
            weight_bytes_peak=(
                full_weight_bytes(self.d, self.c)
                if gp.strategy == STRATEGY_FUSED
                else 0
            ),
            elapsed_ms=elapsed_ms,
            planned_strategy=gp.strategy,
        )
        self.group_execs.append(ge)
        return ge

    def result(self) -> BatchExecution:
        return BatchExecution(
            logits=self.out,
            macs=self.mac_ledger.macs,
            weight_bytes_peak=self.byte_ledger.peak_bytes,
            gemm_events=self.mac_ledger.events,
            groups=self.group_execs,
            elapsed_ms=(time.perf_counter() - self.started_at) * 1000.0,
            fallback_events=list(self.fallback_events),
        )


def _other_strategy(strategy: str) -> str:
    if strategy == STRATEGY_FUSED:
        return STRATEGY_LOWRANK
    if strategy == STRATEGY_LOWRANK:
        return STRATEGY_FUSED
    raise ValueError(f"未知计算策略：{strategy}")


def _alt_macs(d: int, c: int, gp: GroupPlan) -> int:
    """该组走另一条路径的理论 MAC（与 costs 模型一致）。"""
    if gp.strategy == STRATEGY_FUSED:
        return lowrank_macs(d, c, gp.rank, gp.n)
    return fused_macs(d, c, gp.rank, gp.n)


def _alt_bytes(d: int, c: int, gp: GroupPlan, byte_budget: int | None) -> int:
    """另一条路径的额外完整权重字节需求；None 预算视为不限。"""
    alt = _other_strategy(gp.strategy)
    if alt == STRATEGY_FUSED:
        need = full_weight_bytes(d, c)
        if byte_budget is not None and need > byte_budget:
            raise _RecoveryInfeasible(
                "WEIGHT_BYTE_GATE_BLOCKS_FUSED",
                f"切换到 fused 需要物化 {need:,} 字节完整权重，超过字节预算 "
                f"{byte_budget:,}，无法切换。",
            )
        return need
    return 0


class _RecoveryInfeasible(Exception):
    """auto 恢复前的预算/闸门预检发现重算不可行（不是非有限值本身）。"""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


def execute_batch_auto(
    *,
    pinned: PinnedWeights,
    plan: BatchPlan,
    features_by_adapter: dict[str, np.ndarray],
    total_items: int,
    mac_budget: int | None,
    weight_bytes_budget: int | None,
    progress: ProgressCallback | None = None,
) -> BatchExecution:
    """auto 规划的执行 + 同版快照路径切换恢复。

    流程：按规划顺序逐组执行；某组的规划路径算出非有限值时立即停止该
    路径，然后在**重算之前**核对：失败尝试 MAC（已计入台账）+ 该组另一
    路径 MAC + 其余未完成组各自最小 MAC 是否仍在 MAC 预算内，且另一路径
    的字节需求是否在字节预算内。满足则用受理时钉住的同一版快照把该组
    改走另一路径重算（已完成组不重算）；不满足则抛
    :class:`NonFiniteResultError`（其 ``recovery`` 字段说明预检结论），
    整批不出分。
    """
    d, c = pinned.d, pinned.c
    executor = BatchExecutor(
        pinned=pinned, total_items=total_items, progress=progress
    )

    for gi, gp in enumerate(plan.groups):
        xg = features_by_adapter[gp.adapter]
        # 本组开始前的台账值：失败尝试自身 MAC = 失败时刻台账 - 该值。
        group_macs_before_attempt = executor.mac_ledger.macs
        try:
            executor.run_group(gp, xg, attempt=0)
            continue
        except NonFiniteResultError as first_fail:
            failure = first_fail

        # ---- 恢复预检：先给其他未完成的组留足预算，再决定能否重算本组 ----
        alt_strategy = _other_strategy(gp.strategy)
        retry_macs = _alt_macs(d, c, gp)
        try:
            retry_bytes = _alt_bytes(d, c, gp, weight_bytes_budget)
        except _RecoveryInfeasible as gate:
            failure.recovery = {
                "recoverable": False,
                "reason": gate.reason,
                "message": gate.message,
                "alt_strategy": alt_strategy,
                "retry_macs": retry_macs,
            }
            raise failure

        remaining_min = 0
        remaining_groups: list[dict[str, Any]] = []
        for later in plan.groups[gi + 1:]:
            m = min(
                fused_macs(d, c, later.rank, later.n),
                lowrank_macs(d, c, later.rank, later.n),
            )
            remaining_min += m
            remaining_groups.append({"adapter": later.adapter, "version": later.version,
                                     "n": later.n, "rank": later.rank, "minimum_macs": m})

        spent_macs = executor.mac_ledger.macs  # 已含失败尝试的全部 GEMM
        projected_total = spent_macs + retry_macs + remaining_min
        over = mac_budget is not None and projected_total > mac_budget
        if over:
            failure.recovery = {
                "recoverable": False,
                "reason": "RECOVERY_MAC_BUDGET_EXCEEDED",
                "message": (
                    f"重算前预检：已消耗（含失败尝试）{spent_macs:,} MAC，"
                    f"本组改走 {alt_strategy} 需 {retry_macs:,}，"
                    f"其余 {len(remaining_groups)} 个未完成组至少还需 "
                    f"{remaining_min:,}，合计 {projected_total:,} 超过 MAC 预算 "
                    f"{mac_budget:,}，无法在预算内恢复。"
                ),
                "alt_strategy": alt_strategy,
                "spent_macs_including_failed_attempt": spent_macs,
                "retry_macs": retry_macs,
                "remaining_groups_minimum_macs": remaining_min,
                "projected_total_macs": projected_total,
                "mac_budget": mac_budget,
                "remaining_groups": remaining_groups,
            }
            raise failure

        # ---- 预算允许：用同一版快照改走另一路径重算本组 ----
        retry_gp = GroupPlan(
            adapter=gp.adapter,
            version=gp.version,
            indices=list(gp.indices),
            n=gp.n,
            rank=gp.rank,
            strategy=alt_strategy,
            macs=retry_macs,
            weight_bytes_peak=retry_bytes,
            macs_fused=gp.macs_fused,
            macs_lowrank=gp.macs_lowrank,
            bytes_fused_required=gp.bytes_fused_required,
        )
        # 该失败尝试自身消耗的 MAC = 失败时刻台账 - 本组开始前台账。
        failed_attempt_macs = failure.macs_at_failure - group_macs_before_attempt
        failed_attempt_bytes = failure.weight_bytes_peak_at_failure

        try:
            ge = executor.run_group(retry_gp, xg, attempt=1)
        except NonFiniteResultError as second_fail:
            # 另一路径同样产出非有限值：无法恢复，整批不出分。
            # 保留完整失败链：初次失败（规划路径）+ 重试失败（另一路径）。
            second_fail.recovery = {
                "recoverable": False,
                "reason": "ALT_PATH_ALSO_NON_FINITE",
                "message": (
                    f"本组改走 {alt_strategy} 路径后在环节 {second_fail.stage} "
                    "仍产出非有限值，两条路径均无法给出有限 logits。"
                ),
                "alt_strategy": alt_strategy,
                "alt_failure_stage": second_fail.stage,
                "alt_failure_detail": second_fail.detail,
                "first_failure": {
                    "strategy": gp.strategy,
                    "stage": failure.stage,
                    "detail": failure.detail,
                },
                "retry_failure": {
                    "strategy": alt_strategy,
                    "stage": second_fail.stage,
                    "detail": second_fail.detail,
                },
                "failure_chain": [
                    {"strategy": gp.strategy, "stage": failure.stage, "detail": failure.detail},
                    {"strategy": alt_strategy, "stage": second_fail.stage,
                     "detail": second_fail.detail},
                ],
            }
            raise

        ge.planned_strategy = gp.strategy
        ge.failed_attempts.append({
            "strategy": gp.strategy,
            "stage": failure.stage,
            "detail": failure.detail,
            "macs": failed_attempt_macs,
            "weight_bytes_peak": failed_attempt_bytes,
        })
        executor.fallback_events.append(
            FallbackEvent(
                adapter=gp.adapter,
                version=gp.version,
                group_index=gi,
                from_strategy=gp.strategy,
                to_strategy=alt_strategy,
                failure_stage=failure.stage,
                failure_detail=failure.detail,
                failed_attempt_macs=failed_attempt_macs,
                failed_attempt_weight_bytes_peak=failed_attempt_bytes,
                retry_macs=ge.macs,
                retry_weight_bytes_peak=ge.weight_bytes_peak,
                reason=(
                    "AUTO_NON_FINITE_FALLBACK: 规划路径产出非有限值，"
                    "同版快照切换另一路径重算成功"
                ),
            )
        )

    return executor.result()


def execute_batch(
    *,
    pinned: PinnedWeights,
    plan: BatchPlan,
    features_by_adapter: dict[str, np.ndarray],
    total_items: int,
    progress: ProgressCallback | None = None,
) -> BatchExecution:
    """按规划逐组执行整批评分（不做路径切换）。

    显式 ``fused`` / ``lowrank`` 规划走这里：遇到非有限值直接抛出
    :class:`NonFiniteResultError`，由 API 层结构化返回（显式路径不切换）。
    """
    executor = BatchExecutor(
        pinned=pinned, total_items=total_items, progress=progress
    )
    for gp in plan.groups:
        executor.run_group(gp, features_by_adapter[gp.adapter], attempt=0)
    return executor.result()
