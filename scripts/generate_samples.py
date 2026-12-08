#!/usr/bin/env python3
"""生成本地 float64 权重样例与可直接 curl 的示例请求。

产物（均为确定性内容，固定随机种子）::

    weights/W.npy                         共享底座 (d=32, c=6) float64
    weights/manifest.json                 维度/版号/秩/文件清单
    weights/adapters/line_assembly__A.npy  (32, 4) float64
    weights/adapters/line_assembly__B.npy  (4, 6)  float64
    weights/adapters/line_packaging__A.npy (32, 8) float64
    weights/adapters/line_packaging__B.npy (8, 6)  float64
    weights/adapters/line_rework__A.npy     (32, 2) float64
    weights/adapters/line_rework__B.npy     (2, 6)  float64
    examples/sample_request.json          混批示例请求（含两项预算）

用法::

    python scripts/generate_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
ADAPTERS_DIR = WEIGHTS_DIR / "adapters"
EXAMPLES_DIR = ROOT / "examples"

D = 32  # 输入特征维
C = 6   # 质检类别数（logits 维）
SEED = 20261207

# 适配器名 -> (秩 r, 权重随机种子)
ADAPTERS: list[tuple[str, int, int]] = [
    ("line_assembly", 4, 101),
    ("line_packaging", 8, 202),
    ("line_rework", 2, 303),
]

# 示例请求：(适配器名, 条数)。条数刻意让 auto 规划出现 fused/lowrank 混合。
SAMPLE_BATCH: list[tuple[str, int]] = [
    ("line_assembly", 10),
    ("line_packaging", 6),
    ("line_rework", 3),
]


def main() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    W = (rng.standard_normal((D, C)) * 0.6).astype(np.float64)
    np.save(WEIGHTS_DIR / "W.npy", W)

    manifest: dict[str, object] = {
        "d": D,
        "c": C,
        "dtype": "float64",
        "seed": SEED,
        "description": "质检线共享线性分类底座 W 与各线 LoRA 适配器 A/B 的本地 float64 样例",
        "base": {"file": "W.npy", "shape": [D, C], "version": "base-w-v1"},
        "adapters": {},
    }

    for name, rank, seed in ADAPTERS:
        arng = np.random.default_rng(seed)
        A = (arng.standard_normal((D, rank)) * 0.25).astype(np.float64)
        B = (arng.standard_normal((rank, C)) * 0.25).astype(np.float64)
        np.save(ADAPTERS_DIR / f"{name}__A.npy", A)
        np.save(ADAPTERS_DIR / f"{name}__B.npy", B)
        manifest["adapters"][name] = {
            "version": "v1",
            "rank": rank,
            "A_shape": [D, rank],
            "B_shape": [rank, C],
            "A_file": f"adapters/{name}__A.npy",
            "B_file": f"adapters/{name}__B.npy",
        }
        print(f"[weights] {name}: A{A.shape} B{B.shape} float64 -> {ADAPTERS_DIR.name}/")

    (WEIGHTS_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[weights] manifest -> {WEIGHTS_DIR / 'manifest.json'}")
    print(f"[weights] W {W.shape} {W.dtype} -> {WEIGHTS_DIR / 'W.npy'}")

    # 生成示例请求特征（与权重种子独立，固定可复现）。
    frng = np.random.default_rng(SEED + 1)
    items: list[dict[str, object]] = []
    for name, count in SAMPLE_BATCH:
        for _ in range(count):
            feat = (frng.standard_normal(D) * 0.8).astype(np.float64)
            items.append({"features": [round(float(x), 6) for x in feat], "adapter": name})

    request = {
        "mac_budget": 100_000,
        "weight_bytes_budget": 65_536,
        "strategy": "auto",
        "note": "整批双预算：MAC 上限 100000，额外完整权重字节峰值上限 65536（float64）",
        "items": items,
    }
    out = EXAMPLES_DIR / "sample_request.json"
    out.write_text(json.dumps(request, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[example] {len(items)} items -> {out}")


if __name__ == "__main__":
    main()
