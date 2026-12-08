"""矩阵乘成本核算与两项预算下的策略规划。

维度约定（全部 float64）::

    X  : (n, d)   一个适配器组的逐条特征（同适配器样本合批）
    W  : (d, c)   所有质检线共享的线性分类底座
    A  : (d, r)   该线 LoRA A
    B  : (r, c)   该线 LoRA B

两种计算路径
------------
1. ``fused`` —— ``X(W + AB)``：
   - 合并乘法 ``A @ B``：m×k×n = d·r·c 次乘加，并产生一个 d×c 的
     中间完整权重矩阵 ``AB``（随后原地加上 W 成为 ``W+AB``，复用同一存储）；
   - 主乘 ``X @ (W+AB)``：n·d·c 次乘加。
   - 额外完整权重字节峰值 = ``d*c*8``（一个 d×c float64 矩阵）。

2. ``lowrank`` —— ``XW + (XA)B``：
   - ``X @ W``：n·d·c；``X @ A``：n·d·r；``(XA) @ B``：n·r·c。
   - 不物化任何 d×c 的完整附加权重矩阵，额外完整权重字节峰值 = 0
     （A/B 是低秩因子，XA 是激活而非权重）。

密集矩阵乘一律按 m×k×n 计数；逐元素加不算密集乘加。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import (
    ITEMSIZE_FLOAT64,
    STRATEGY_AUTO,
    STRATEGY_FUSED,
    STRATEGY_LOWRANK,
)
from .errors import BudgetInfeasible

# 一个 d×c float64 完整权重矩阵的字节数（fused 路径的额外权重峰值）。
def full_weight_bytes(d: int, c: int) -> int:
    return d * c * ITEMSIZE_FLOAT64


@dataclass(frozen=True)
class GroupSpec:
    """受理后、规划前的一个适配器合批组。"""

    adapter: str
    version: str
    indices: tuple[int, ...]
    n: int
    rank: int


@dataclass
class GroupPlan:
    """一个组最终选定的计算方案与核算用量。"""

    adapter: str
    version: str
    indices: list[int]
    n: int
    rank: int
    strategy: str
    macs: int
    weight_bytes_peak: int
    macs_fused: int
    macs_lowrank: int
    bytes_fused_required: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "version": self.version,
            "item_indices": list(self.indices),
            "count": self.n,
            "rank": self.rank,
            "strategy": self.strategy,
            "macs": self.macs,
            "weight_bytes_peak": self.weight_bytes_peak,
            "macs_fused": self.macs_fused,
            "macs_lowrank": self.macs_lowrank,
            "bytes_fused_required": self.bytes_fused_required,
        }


@dataclass
class BatchPlan:
    groups: list[GroupPlan]
    strategy_pref: str
    macs: int
    weight_bytes_peak: int
    mac_budget: int | None
    weight_bytes_budget: int | None
    fused_bytes_required: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_pref": self.strategy_pref,
            "feasible": True,
            "total_macs": self.macs,
            "weight_bytes_peak": self.weight_bytes_peak,
            "mac_budget": self.mac_budget,
            "weight_bytes_budget": self.weight_bytes_budget,
            "fused_bytes_required": self.fused_bytes_required,
            "groups": [g.to_dict() for g in self.groups],
        }


def fused_macs(d: int, c: int, r: int, n: int) -> int:
    """X(W+AB) 路径的密集乘加总数。"""
    return d * r * c + n * d * c


def lowrank_macs(d: int, c: int, r: int, n: int) -> int:
    """XW+(XA)B 路径的密集乘加总数。"""
    return n * d * c + n * d * r + n * r * c


def _budget_text(value: int | None) -> str:
    return "不限" if value is None else f"{value:,}"


def plan_batch(
    *,
    specs: list[GroupSpec],
    d: int,
    c: int,
    mac_budget: int | None,
    weight_bytes_budget: int | None,
    strategy_pref: str = STRATEGY_AUTO,
) -> BatchPlan:
    """在两项预算内搜索可行的逐组策略组合。

    字节峰值是“批内同时存在的额外完整权重矩阵”的峰值：各组顺序执行、
    临时矩阵在用完后释放，且所有 fused 组需要的都是同一个 d×c 尺寸，
    因此批峰值 = ``d*c*8``（只要存在 fused 组），否则为 0。字节约束对
    fused 是一个全局开关。MAC 预算是各组之和。

    auto 模式下，在字节约束允许的策略集合内为每组取 MAC 更小的路径，
    得到的就是满足字节约束的最小 MAC 组合；若它仍超 MAC 预算，则不存在
    任何可行组合。
    """
    if not specs:
        raise BudgetInfeasible("批次为空，没有可评分的样本组", {"reason": "EMPTY_BATCH"})

    fused_bytes = full_weight_bytes(d, c)
    bytes_allows_fused = weight_bytes_budget is None or weight_bytes_budget >= fused_bytes

    group_plans: list[GroupPlan] = []
    diagnostics: list[dict[str, Any]] = []

    for spec in specs:
        mf = fused_macs(d, c, spec.rank, spec.n)
        ml = lowrank_macs(d, c, spec.rank, spec.n)
        gp = GroupPlan(
            adapter=spec.adapter,
            version=spec.version,
            indices=list(spec.indices),
            n=spec.n,
            rank=spec.rank,
            strategy=STRATEGY_AUTO,  # 占位，下面确定
            macs=0,
            weight_bytes_peak=0,
            macs_fused=mf,
            macs_lowrank=ml,
            bytes_fused_required=fused_bytes,
        )

        if strategy_pref == STRATEGY_FUSED:
            if not bytes_allows_fused:
                diagnostics.append(
                    {
                        "adapter": spec.adapter,
                        "version": spec.version,
                        "strategy": STRATEGY_FUSED,
                        "required_weight_bytes": fused_bytes,
                        "weight_bytes_budget": weight_bytes_budget,
                    }
                )
                continue
            gp.strategy = STRATEGY_FUSED
            gp.macs = mf
            gp.weight_bytes_peak = fused_bytes
        elif strategy_pref == STRATEGY_LOWRANK:
            gp.strategy = STRATEGY_LOWRANK
            gp.macs = ml
            gp.weight_bytes_peak = 0
        else:  # auto：字节允许时选 MAC 更省的路径
            if bytes_allows_fused and mf < ml:
                gp.strategy = STRATEGY_FUSED
                gp.macs = mf
                gp.weight_bytes_peak = fused_bytes
            else:
                gp.strategy = STRATEGY_LOWRANK
                gp.macs = ml
                gp.weight_bytes_peak = 0
        group_plans.append(gp)

    # 显式 fused 但字节预算不足：在推理前拒绝，并说明原因与可行替代。
    if strategy_pref == STRATEGY_FUSED and diagnostics:
        need = fused_bytes
        lowrank_total = sum(lowrank_macs(d, c, s.rank, s.n) for s in specs)
        msg = (
            f"额外完整权重矩阵字节预算不足：强制 fused 路径 X(W+AB) 需要物化 "
            f"d×c={d}×{c} 的 float64 中间完整权重 AB（合并后的 W+AB 复用同一存储），"
            f"峰值 {need:,} 字节；本批上限仅 {_budget_text(weight_bytes_budget)} 字节。"
            f"可将 weight_bytes_budget 提高到 ≥{need:,}，或改用 strategy=\"lowrank\" "
            f"（XW+(XA)B，不产生 d×c 完整附加权重，整批 lowrank 核算为 "
            f"{lowrank_total:,} 次 MAC），或使用 strategy=\"auto\" "
            f"由规划器在预算内自动选择。"
        )
        raise BudgetInfeasible(
            msg,
            {
                "reason": "WEIGHT_BYTES_BUDGET_TOO_SMALL_FOR_FUSED",
                "required_weight_bytes": need,
                "weight_bytes_budget": weight_bytes_budget,
                "d": d,
                "c": c,
                "fused_groups": diagnostics,
                "lowrank_macs_total": lowrank_total,
            },
        )

    total_macs = sum(g.macs for g in group_plans)
    peak_bytes = max((g.weight_bytes_peak for g in group_plans), default=0)

    # 字节上限的最终核对（auto 已在选择时遵守；这里防御性复核）。
    if weight_bytes_budget is not None and peak_bytes > weight_bytes_budget:
        raise BudgetInfeasible(
            f"额外完整权重矩阵字节峰值 {peak_bytes:,} 超过上限 "
            f"{weight_bytes_budget:,} 字节，且不存在更低峰值的可行组合。",
            {
                "reason": "WEIGHT_BYTES_BUDGET_EXCEEDED",
                "actual_peak": peak_bytes,
                "weight_bytes_budget": weight_bytes_budget,
            },
        )

    # MAC 预算核对。为给出“是否真的无解”的结论，再算一次忽略预算时的
    # 逐组最小 MAC 组合（auto 的选择在字节闸门允许 fused 时正是它）。
    min_mac_combo = 0
    for spec in specs:
        min_mac_combo += min(
            fused_macs(d, c, spec.rank, spec.n),
            lowrank_macs(d, c, spec.rank, spec.n),
        )
    mandatory_xw = sum(s.n * d * c for s in specs)  # 两条路径都绕不开的 XW 类主乘

    if mac_budget is not None and total_macs > mac_budget:
        if strategy_pref == STRATEGY_FUSED:
            hint = (
                f"当前强制 fused 组合需要 {total_macs:,} 次乘加；"
                f"同批全部改走 lowrank 需要 {sum(g.macs_lowrank for g in group_plans):,} 次。"
            )
        elif strategy_pref == STRATEGY_LOWRANK:
            hint = (
                f"当前强制 lowrank 组合需要 {total_macs:,} 次乘加；"
                f"同批全部改走 fused 需要 {sum(g.macs_fused for g in group_plans):,} 次。"
            )
        else:
            hint = (
                "auto 已在字节约束内为每组选择 MAC 最小的路径，"
                f"该最小组合仍需 {total_macs:,} 次乘加。"
            )
        msg = (
            f"乘加数预算不足：本批 {len(specs)} 个适配器组、共 "
            f"{sum(s.n for s in specs)} 条样本，选定组合核算为 {total_macs:,} 次 MAC，"
            f"超过上限 {mac_budget:,}。{hint} "
            f"两条路径都必须完成的主矩阵乘 X@W/X@(W+AB) 至少需要 {mandatory_xw:,} 次 MAC；"
            f"不考虑字节约束时逐组最优组合下限为 {min_mac_combo:,}。"
            "请提高 mac_budget、减少样本数或改用更省的计算路径。"
        )
        raise BudgetInfeasible(
            msg,
            {
                "reason": "MAC_BUDGET_EXCEEDED",
                "required_macs": total_macs,
                "mac_budget": mac_budget,
                "mandatory_main_macs": mandatory_xw,
                "minimum_combo_macs": min_mac_combo,
                "bytes_peak": peak_bytes,
                "group_requirements": [g.to_dict() for g in group_plans],
            },
        )

    return BatchPlan(
        groups=group_plans,
        strategy_pref=strategy_pref,
        macs=total_macs,
        weight_bytes_peak=peak_bytes,
        mac_budget=mac_budget,
        weight_bytes_budget=weight_bytes_budget,
        fused_bytes_required=fused_bytes,
    )
