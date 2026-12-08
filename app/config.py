"""运行配置：权重目录、监听地址等均可通过环境变量覆盖。"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

WEIGHTS_DIR: Path = Path(
    os.environ.get("QC_WEIGHTS_DIR", str(REPO_ROOT / "weights"))
).expanduser().resolve()

HOST: str = os.environ.get("QC_HOST", "0.0.0.0")
PORT: int = int(os.environ.get("QC_PORT", "8000"))

# 权重与计算统一使用 float64（题目要求本地 float64 权重样例）。
WEIGHT_DTYPE = "float64"
ITEMSIZE_FLOAT64 = 8

# 自动规划时，策略偏好的合法取值。
STRATEGY_AUTO = "auto"
STRATEGY_FUSED = "fused"      # X(W + AB)
STRATEGY_LOWRANK = "lowrank"  # XW + (XA)B
VALID_STRATEGIES = (STRATEGY_AUTO, STRATEGY_FUSED, STRATEGY_LOWRANK)

# 请求字段别名，兼容不同调用方的命名习惯。
ITEM_KEYS = ("items", "samples", "requests", "data", "batch")
FEATURE_KEYS = ("features", "feature", "x", "vector", "values", "input", "inputs")
ADAPTER_KEYS = ("adapter", "adapter_name", "adapter_id", "line", "line_name", "line_id")
MAC_BUDGET_KEYS = ("mac_budget", "mac_limit", "macs_budget", "max_macs", "mac_cap")
BYTE_BUDGET_KEYS = (
    "weight_bytes_budget",
    "weight_bytes_limit",
    "bytes_budget",
    "max_weight_bytes",
    "weight_bytes_cap",
)
STRATEGY_KEYS = ("strategy", "compute", "compute_mode", "mode")
