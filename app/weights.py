"""版本化权重注册表。

设计要点
--------
* 共享底座 ``W`` 与每条质检线的 LoRA 因子 ``A`` / ``B`` 全部以 float64 保存，
  注册时即拷贝并转为 float64，之后**任何计算都不得原地修改快照数组**。
* 每次替换适配器（含改变秩）都会生成一个新的不可变 :class:`AdapterSnapshot`，
  旧版本继续保留——在途批次在受理时通过 :meth:`WeightRegistry.pin` 拿到一组
  快照引用，换版不会等旧批结束，也不会改变旧批使用的权重。
* 注册表内部用可重入锁保护“当前版号 / 版本表”的读写；NumPy 计算在锁外进行。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import AdapterNotFound, VersionConflict, WeightShapeError

BASE_VERSION = "base-w-v1"


def array_fingerprint(arr: np.ndarray) -> str:
    """对 float64 字节内容做稳定指纹（用于幂等替换与排障）。"""
    raw = np.ascontiguousarray(arr, dtype=np.float64).tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class AdapterSnapshot:
    """某条质检线适配器的一个不可变版本。

    A 的形状为 ``(d, r)``，B 的形状为 ``(r, c)``，与共享 W ``(d, c)`` 对齐；
    秩 ``r`` 可以随版本变化。
    """

    name: str
    version: str
    rank: int
    A: np.ndarray
    B: np.ndarray
    fingerprint: str
    created_at: float
    source: str = "replace"

    def summary(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "version": self.version,
            "rank": self.rank,
            "A_shape": list(self.A.shape),
            "B_shape": list(self.B.shape),
            "dtype": str(self.A.dtype),
            "fingerprint": self.fingerprint,
            "created_at": self.created_at,
            "source": self.source,
        }


@dataclass(frozen=True)
class PinnedWeights:
    """一个批次在**受理时刻**钉住的整套权重：同一套 W 与各适配器快照。"""

    W: np.ndarray
    base_version: str
    d: int
    c: int
    snapshots: dict[str, AdapterSnapshot]

    def adapter(self, name: str) -> AdapterSnapshot:
        return self.snapshots[name]


class WeightRegistry:
    """线程安全的适配器版本注册表（进程内单例，API 与自测共用）。"""

    def __init__(self, W: np.ndarray, base_version: str = BASE_VERSION) -> None:
        w = np.asarray(W, dtype=np.float64)
        if w.ndim != 2:
            raise WeightShapeError(f"底座 W 必须是二维矩阵，实际形状 {w.shape}")
        self._W: np.ndarray = w.copy()
        self.base_version: str = base_version
        self.d: int = int(self._W.shape[0])
        self.c: int = int(self._W.shape[1])

        self._lock = threading.RLock()
        # name -> version -> snapshot（保留全部历史版本，供在途批次与复核）
        self._versions: dict[str, dict[str, AdapterSnapshot]] = {}
        # name -> 当前生效版本号
        self._current: dict[str, str] = {}
        # name -> 已注册版本序号，用于自动生成 v2/v3/...
        self._seq: dict[str, int] = {}

    # ------------------------------------------------------------------ 查询
    @property
    def W(self) -> np.ndarray:
        """共享底座只读引用；调用方严禁原地修改。"""
        return self._W

    def adapter_names(self) -> list[str]:
        with self._lock:
            return sorted(self._current.keys())

    def current_version(self, name: str) -> str:
        with self._lock:
            if name not in self._current:
                raise AdapterNotFound(f"未知适配器 {name!r}，已注册：{self.adapter_names()}")
            return self._current[name]

    def get_current(self, name: str) -> AdapterSnapshot:
        version = self.current_version(name)
        return self.get(name, version)

    def get(self, name: str, version: str) -> AdapterSnapshot:
        with self._lock:
            table = self._versions.get(name)
            if not table or version not in table:
                raise AdapterNotFound(
                    f"适配器 {name!r} 没有版本 {version!r}；"
                    f"可用版本：{sorted(table.keys()) if table else []}"
                )
            return table[version]

    def list_adapters(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for name in sorted(self._current):
                snap = self._versions[name][self._current[name]]
                out.append(
                    {
                        "name": name,
                        "current_version": snap.version,
                        "rank": snap.rank,
                        "A_shape": list(snap.A.shape),
                        "B_shape": list(snap.B.shape),
                        "dtype": "float64",
                        "fingerprint": snap.fingerprint,
                        "versions": sorted(self._versions[name].keys()),
                    }
                )
            return out

    def adapter_detail(self, name: str) -> dict[str, Any]:
        with self._lock:
            if name not in self._current:
                raise AdapterNotFound(f"未知适配器 {name!r}")
            table = self._versions[name]
            current = self._current[name]
            return {
                "name": name,
                "current_version": current,
                "base_version": self.base_version,
                "base_shape": [self.d, self.c],
                "versions": [s.summary() for v, s in sorted(table.items())],
            }

    def activate(self, name: str, version: str) -> AdapterSnapshot:
        """把适配器的当前生效版切回一个**已存在**的历史版本（不新建快照）。

        用于运维回滚（例如非有限值演示后恢复样例 v1）；在途批次已钉住的
        快照不受影响，新请求立即使用被激活的版本。
        """
        with self._lock:
            table = self._versions.get(name)
            if not table or version not in table:
                raise AdapterNotFound(
                    f"适配器 {name!r} 没有版本 {version!r}；"
                    f"可用版本：{sorted(table.keys()) if table else []}"
                )
            self._current[name] = version
            return table[version]

    def pin(self, names: list[str]) -> PinnedWeights:
        """受理时调用：把本批涉及的适配器当前版本一次性钉住。

        锁内只做引用解析；返回的 :class:`PinnedWeights` 之后不再受
        ``replace`` / ``activate`` 影响。重复名称只解析一次。
        """
        unique: list[str] = []
        for n in names:
            if n not in unique:
                unique.append(n)
        with self._lock:
            snaps: dict[str, AdapterSnapshot] = {}
            for n in unique:
                version = self._current.get(n)
                if version is None or n not in self._versions or version not in self._versions[n]:
                    raise AdapterNotFound(
                        f"未知适配器 {n!r}，已注册：{sorted(self._current.keys())}"
                    )
                snaps[n] = self._versions[n][version]
        return PinnedWeights(
            W=self._W,
            base_version=self.base_version,
            d=self.d,
            c=self.c,
            snapshots=snaps,
        )

    # ------------------------------------------------------------------ 写入
    def _coerce_factors(
        self, name: str, A: np.ndarray, B: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        a = np.asarray(A, dtype=np.float64)
        b = np.asarray(B, dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2:
            raise WeightShapeError(
                f"适配器 {name!r} 的 A/B 必须是二维矩阵，"
                f"收到 A.shape={a.shape}, B.shape={b.shape}"
            )
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise WeightShapeError(f"适配器 {name!r} 的 A/B 含 NaN/Inf")
        if a.shape[0] != self.d:
            raise WeightShapeError(
                f"适配器 {name!r} 的 A 行数 {a.shape[0]} 与 W 输入维 d={self.d} 不一致"
            )
        if b.shape[1] != self.c:
            raise WeightShapeError(
                f"适配器 {name!r} 的 B 列数 {b.shape[1]} 与 W 输出维 c={self.c} 不一致"
            )
        r = int(a.shape[1])
        if b.shape[0] != r:
            raise WeightShapeError(
                f"适配器 {name!r} 的秩不匹配：A 的秩维={r}，B 的行数={b.shape[0]}"
            )
        if r < 1:
            raise WeightShapeError(f"适配器 {name!r} 的秩必须 ≥ 1，收到 r={r}")
        # 拷贝，确保注册表持有的数组与调用方传入的缓冲区彻底脱钩。
        return np.array(a, dtype=np.float64, copy=True), np.array(b, dtype=np.float64, copy=True), r

    def register_initial(
        self,
        name: str,
        A: np.ndarray,
        B: np.ndarray,
        version: str = "v1",
        source: str = "sample",
    ) -> AdapterSnapshot:
        """注册样例适配器的初始版本。"""
        a, b, r = self._coerce_factors(name, A, B)
        snap = AdapterSnapshot(
            name=name,
            version=str(version),
            rank=r,
            A=a,
            B=b,
            fingerprint=array_fingerprint(a) + "-" + array_fingerprint(b),
            created_at=time.time(),
            source=source,
        )
        with self._lock:
            if name in self._versions and snap.version in self._versions[name]:
                raise VersionConflict(
                    f"适配器 {name!r} 的版本 {snap.version} 已存在"
                )
            self._versions.setdefault(name, {})[snap.version] = snap
            self._current[name] = snap.version
            self._seq[name] = max(self._seq.get(name, 0), _version_number(snap.version))
        return snap

    def replace(
        self,
        name: str,
        A: np.ndarray,
        B: np.ndarray,
        version: str | None = None,
        source: str = "api-replace",
    ) -> AdapterSnapshot:
        """运行中替换适配器（可同时改变秩）。

        * 不传 ``version`` 时自动分配 ``v<seq+1>``；
        * 显式版本号若与已有快照指纹相同，幂等返回旧快照；
        * 显式版本号已存在但权重不同 → :class:`VersionConflict`。
        替换后新请求立即使用新版本；已受理批次继续使用旧快照。
        """
        a, b, r = self._coerce_factors(name, A, B)
        fp = array_fingerprint(a) + "-" + array_fingerprint(b)
        with self._lock:
            table = self._versions.setdefault(name, {})
            if version is None:
                seq = self._seq.get(name, len(table)) + 1
                version = f"v{seq}"
            else:
                version = str(version)
                if version in table:
                    old = table[version]
                    if old.fingerprint == fp:
                        return old  # 幂等
                    raise VersionConflict(
                        f"适配器 {name!r} 的版本 {version} 已存在但权重不同；"
                        "请使用新的版号或省略 version 自动分配"
                    )
            snap = AdapterSnapshot(
                name=name,
                version=version,
                rank=r,
                A=a,
                B=b,
                fingerprint=fp,
                created_at=time.time(),
                source=source,
            )
            table[version] = snap
            self._current[name] = version
            self._seq[name] = max(self._seq.get(name, 0), _version_number(version))
            return snap


def _version_number(version: str) -> int:
    """从 ``v12`` 这类版号里取数字；取不到就用哈希兜底为 1。"""
    digits = "".join(ch for ch in version if ch.isdigit())
    return int(digits) if digits else 1


def load_registry(weights_dir: Path | str) -> WeightRegistry:
    """从本地 float64 样例目录加载注册表。

    目录结构（由 ``scripts/generate_samples.py`` 生成）::

        weights/
          W.npy                 # 共享底座 (d, c) float64
          manifest.json         # 维度、适配器版号/秩/文件路径
          adapters/<name>__A.npy
          adapters/<name>__B.npy
    """
    wdir = Path(weights_dir)
    manifest_path = wdir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"权重清单不存在：{manifest_path}；请先运行 "
            "`python scripts/generate_samples.py` 生成本地 float64 权重样例"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    W = np.load(wdir / manifest.get("base", {}).get("file", "W.npy"), allow_pickle=False)
    registry = WeightRegistry(W, base_version=manifest.get("base", {}).get("version", BASE_VERSION))
    for name, info in manifest.get("adapters", {}).items():
        A = np.load(wdir / info["A_file"], allow_pickle=False)
        B = np.load(wdir / info["B_file"], allow_pickle=False)
        registry.register_initial(
            name=name,
            A=A,
            B=B,
            version=info.get("version", "v1"),
            source="sample",
        )
    return registry
