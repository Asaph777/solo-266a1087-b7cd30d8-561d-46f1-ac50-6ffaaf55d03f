"""统一的业务错误类型。

API 层把 :class:`QcError` 转成结构化 JSON 错误响应；预算类错误发生在
任何推理计算之前，响应中会带完整的可行性核算明细。
"""

from __future__ import annotations

from typing import Any


class QcError(Exception):
    """所有可预期的请求/核算错误的基类。"""

    code: str = "QC_ERROR"
    http_status: int = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class RequestParseError(QcError):
    """请求体结构或字段不合法。"""

    code = "BAD_REQUEST"
    http_status = 400


class FeatureInvalid(QcError):
    """特征向量长度/数值不合法。"""

    code = "FEATURE_INVALID"
    http_status = 400


class AdapterNotFound(QcError):
    """请求引用了不存在的适配器名。"""

    code = "ADAPTER_NOT_FOUND"
    http_status = 404


class WeightShapeError(QcError):
    """替换进来的 A/B 与共享 W 的维度/秩不匹配。"""

    code = "WEIGHT_SHAPE_MISMATCH"
    http_status = 400


class VersionConflict(QcError):
    """显式指定的版号已存在但权重不同。"""

    code = "VERSION_CONFLICT"
    http_status = 409


class BudgetInfeasible(QcError):
    """两项预算内找不到任何可行的策略组合；推理尚未开始。"""

    code = "BUDGET_INFEASIBLE"
    http_status = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details)


class NonFiniteComputation(QcError):
    """矩阵乘或相加产出了 NaN/Inf 等非有限值，本批无法给出可信评分。

    与请求输入本身含 NaN/Inf（:class:`FeatureInvalid`，400）不同：这里输入与
    权重都是有限值，非有限值是在数值计算过程中溢出/相消产生的。auto 路径
    尝试同版快照切换另一路径仍失败、或剩余预算不足以完成切换时返回本错误，
    整批不出分，details 写明出错产线、版号、环节与实际用量。
    """

    code = "NON_FINITE_RESULT"
    http_status = 422

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details)
