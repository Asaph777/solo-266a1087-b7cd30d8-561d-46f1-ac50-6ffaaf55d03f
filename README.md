# 质检线 LoRA 混批推理服务（FastAPI + NumPy + float64）

多条质检线**共用一个线性分类底座 `W`**（形状 `d×c`，float64），每条线持有自己的
LoRA 适配器 `A (d×r)`、`B (r×c)`（秩 `r` 可随版本变化）。服务按请求逐条接收
`features + adapter`，把**同一适配器的样本合批**，在整批的**乘加数（MAC）预算**与
**额外完整权重矩阵字节峰值预算**两项约束下，自动选择 `X(W+AB)`（fused）或
`XW+(XA)B`（lowrank）路径完成评分，返回**原始顺序 logits、适配器版号与实际用量**；
预算内不存在可行组合时，在任何推理计算之前返回带核算明细的中文原因。运行中可通过
管理接口替换适配器权重与秩，在途批次继续使用受理时钉住的同一套权重。

---

## 1. 快速开始（Docker Compose）

```bash
# 仓库根目录（已附带本地 float64 权重样例 weights/）
docker compose up --build
# 服务就绪后：
curl -s http://127.0.0.1:8000/health | jq
bash examples/api_example.sh          # 健康检查 + 混批评分 + 换版 + 双额度演示
python3 examples/client.py            # 仅用标准库的可运行客户端（系统 python3 即可）
```

- 服务端口：`8000`（compose 已映射 `8000:8000`，并带 `/health` 健康检查）。
- 首次构建会按 `requirements.txt`（与 `requirements.lock` 同内容的实测冻结清单）安装
  NumPy / FastAPI / Uvicorn；容器入口在 `weights/manifest.json` 缺失时会自动运行
  `scripts/generate_samples.py` 生成确定性 float64 样例。
- `docker-compose.yml` 把宿主 `./weights` 只读挂载到 `/app/weights`；运行时换版只改
  进程内存中的版本表，不写回样例文件。

本地直接运行（无 Docker 时，已在 Python 3.11 + 下列版本实测）：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_samples.py
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

## 2. 目录与实现内容

| 路径 | 内容 |
| --- | --- |
| `app/config.py` | 路径、常量、请求字段别名、策略别名 |
| `app/errors.py` | 结构化业务错误（预算不可行 / 适配器不存在 / 形状冲突 / 非有限值 `NON_FINITE_RESULT` 422 等） |
| `app/weights.py` | float64 权重加载；线程安全的**版本化注册表**；`pin()` 受理时钉住快照；运行时换版/换秩/`activate()` 回滚历史版，历史版本保留 |
| `app/costs.py` | 两种路径的 m×k×n 成本模型、字节峰值模型、双预算可行组合搜索与中文拒因 |
| `app/engine.py` | NumPy 执行器：每次 GEMM/相加后 `np.isfinite` 闸门；`MacLedger` 精确计数、`BytePeakLedger` 记完整权重峰值；有状态 `BatchExecutor` 支持单组换路径重算（已完成组不重算）、auto 恢复预检与失败链、原序回填 |
| `app/api.py` | FastAPI 路由：`/infer`（及 `/api/v1/infer`、`/v1/infer`、`/score`、`/predict`）、`/health`、`/adapters`、换版接口；同步端点走线程池，支持真并发交错 |
| `scripts/generate_samples.py` | 固定种子生成 `weights/W.npy`、3 条线的 A/B `.npy`、`manifest.json` 与 `examples/sample_request.json`（全部 float64） |
| `scripts/selfcheck.py` | 263 项端到端自测：双额度边界、原序数值复核、并发换版压力、确定性“计算中换版”交错、**非有限值防护与 auto 同版快照回退/额度不足/显式不切换（T15a–T15j）**、示例客户端、Compose 静态核对 |
| `scripts/docker_entrypoint.sh` | 容器入口：缺权重时生成样例后 `exec uvicorn` |
| `examples/client.py` | 零第三方依赖的 API 示例客户端（默认示例 / `--replace-demo` / `--budget-demo` / `--nonfinite-demo`） |
| `examples/api_example.sh` | curl + 客户端的完整走查脚本 |
| `examples/sample_request.json` | 19 条 / 3 条线的混批示例请求（含双预算） |
| `Dockerfile` / `docker-compose.yml` / `.dockerignore` | 容器化交付 |
| `requirements.txt` / `requirements.lock` | 实测冻结依赖（NumPy 2.4.6、FastAPI 0.165.2、Uvicorn 0.56.0 等） |
| `reports/` | 自测结构化结果与运行日志、真实响应样例 |
| `docs/TEST_REPORT.md` | 实测报告（命令、逐项结果、关键数字） |

样例维度：`d=32`（特征维）、`c=6`（质检类别）；三条线初始秩分别为
`line_assembly r=4`、`line_packaging r=8`、`line_rework r=2`。

## 3. 计算与额度核算模型

设某适配器组有 `n` 条样本，`X:(n,d)`，`W:(d,c)`，`A:(d,r)`，`B:(r,c)`，
权重均为 float64（每元素 8 字节）。

| 路径 | 密集矩阵乘（一律 m×k×n 计数） | MAC 合计 | 额外完整权重字节峰值 |
| --- | --- | --- | --- |
| `fused`：`X(W+AB)` | `A@B` = d·r·c（**合并乘法，占额度**，产出中间完整权重 AB）；`X@(W+AB)` = n·d·c | `drc + ndc` | `d·c·8`（AB 分配后原地 `AB += W` 变成 W+AB，**复用同一块 d×c 存储**，峰值即一个完整矩阵） |
| `lowrank`：`XW+(XA)B` | `X@W` = n·d·c；`X@A` = n·d·r；`(XA)@B` = n·r·c | `ndc + ndr + nrc` | `0`（不物化 d×c 完整附加权重；A/B 是低秩因子，XA 是激活） |

- MAC 预算是**所有组所选路径之和**；字节峰值是**批内峰值**：各组顺序执行、临时矩阵
  用完即释放，而所有 fused 组需要的完整矩阵都是同一个 `d×c` 尺寸，故批峰值为
  `d·c·8`（存在 fused 组时）否则 0。
- 逐元素加（`W+AB`、logits 相加）与数组拷贝不计入密集乘加；W 本体是共享底座，
  不计入“额外完整权重”额度。
- 实际用量由执行器台账给出：每次 GEMM 后累加精确的 `m*k*n`，字节台账记录驻留峰值；
  自测中实际 MAC 与规划值、与分组之和**全部精确相等**。

### 规划算法（`app/costs.py`）

1. 受理时解析请求、把每条样本按适配器分组，并**钉住**各适配器当前版本快照。
2. 对每组计算两条路径的 MAC 与字节需求。
3. `strategy="auto"`（默认）：字节约束允许 fused（`byte_budget ≥ d·c·8`）时，
   逐组选 MAC 更小的路径——这给出满足字节约束的**最小 MAC 组合**；字节不足则全部
   走 lowrank。`strategy="fused"` / `"lowrank"` 则强制全组同一路径并按该路径核算。
4. 若 `总 MAC > mac_budget` 或（强制 fused 时）`字节需求 > byte_budget`，
   抛 `BudgetInfeasible`，HTTP 400，`details` 中带每组需求、共同主乘下限、
   最小组合下限与可选替代；**此时不会调用引擎**。
5. 规划通过后，引擎只用同一套钉住快照与方案执行；响应回传每组策略、版号、
   规划/实际 MAC 与字节峰值。

边界均为“上限含等号”：自测覆盖 `mac_budget = 规划MAC`（通过且用量精确相等）、
`byte_budget = 1536 = d·c·8`（fused 选中）与 `1535`（auto 回退 lowrank）。

## 3.5 非有限值（NaN/Inf）防护与 auto 同版快照路径切换

输入特征与 W/A/B 在受理时都校验为有限值，但 float64 计算仍可能**在矩阵乘或
逐元素相加阶段溢出/相消**，产生 NaN/Inf（例如 `A@B` 或 `X@(W+AB)` 超过
~1.8e308）。服务对此有明确约定：

1. **立即停止当前路径**：执行器在**每次 GEMM 之后、每次逐元素相加之后**立即
   `np.isfinite` 检查；一旦发现非有限值，当前组的当前路径立刻终止，不再执行
   后续算子，也不会把非有限值写进输出。
2. **auto 同版快照切换**：仅当 `strategy="auto"` 时，用**受理时钉住的同一版
   快照**把该组改走另一条路径重算（fused↔lowrank）；已经算好的组**不重算**，
   台账持续累积。显式 `strategy="fused"/"lowrank"` **不切换**，直接结构化报错。
3. **失败尝试计入用量**：失败路径已完成的 GEMM 仍按 `m×k×n` 计入整批 MAC；
   fused 已物化的完整权重字节峰值也如实登记。响应里
   `usage.macs`（含失败）、`usage.failed_attempt_macs`、`usage.successful_macs`
   分列；`groups[].failed_attempts` 与顶层 `fallback_events` 记录每次切换的
   产线、版号、失败环节、失败/重算用量。
4. **重算前先给未完成组留足预算**：恢复预检要求
   `已耗 MAC（含失败尝试）+ 本组另一路径 MAC + 其余每个未完成组的最小 MAC`
   不超过 `mac_budget`，且另一路径的额外完整权重字节需求不超过
   `weight_bytes_budget`。不足则**不发起重算**，直接结构化失败，整批不出分。
5. **恢复成功**后仍按**输入顺序**返回整批 logits 与实际用量；`recovered=true`
   标记本批发生过切换，组对象同时给出 `planned_strategy` 与最终 `strategy`。
6. **无法恢复**（预算不足、备选路径超字节闸门、或两条路径都产出非有限值）时
   返回 HTTP **422 `NON_FINITE_RESULT`**（注意不是 500），`details` 写明出错
   **产线、版号、环节（stage）、失败链与截至失败的实际用量**，整批不出分。

结构化错误体（摘录）：

```json
{
  "ok": false,
  "error": {
    "code": "NON_FINITE_RESULT",
    "message": "产线 line_rework（适配器版号 t15-overflow-r2）在 fused 路径的环节 A@B(merge) ... 截至失败实际已用 384 次 MAC、额外完整权重字节峰值 0 字节。整批不出分 ...",
    "details": {
      "reason": "NON_FINITE_RESULT",
      "failed_group": {"adapter": "line_rework", "version": "t15-overflow-r2",
                       "group_index": 0, "strategy": "fused", "stage": "A@B(merge)",
                       "failure_chain": [{"strategy": "fused", "stage": "A@B(merge)", "...": "..."}]},
      "recovery": {"recoverable": false, "reason": "RECOVERY_MAC_BUDGET_EXCEEDED",
                   "spent_macs_including_failed_attempt": 384, "retry_macs": 2144,
                   "remaining_groups_minimum_macs": 0, "projected_total_macs": 2528,
                   "mac_budget": 1920},
      "actual_usage": {"macs": 384, "weight_bytes_peak": 0,
                       "mac_budget": 1920, "weight_bytes_budget": 65536}
    }
  }
}
```

`recovery.reason` 取值：`EXPLICIT_STRATEGY_NO_SWITCH`（显式路径不切换）、
`RECOVERY_MAC_BUDGET_EXCEEDED`（重算会超 MAC 预算）、
`WEIGHT_BYTE_GATE_BLOCKS_FUSED`（备选 fused 的完整权重字节超预算）、
`ALT_PATH_ALSO_NON_FINITE`（两条路径都非有限，附完整 `failure_chain`）。


## 4. API

### `POST /infer`（别名：`/api/v1/infer`、`/v1/infer`、`/score`、`/predict`）

请求体（规范字段；括号内为兼容别名，均已实测）：

```json
{
  "items": [
    {"features": [0.1, 0.2], "adapter": "line_assembly"}
  ],
  "mac_budget": 100000,
  "weight_bytes_budget": 65536,
  "strategy": "auto"
}
```

- `items`（别名 `samples/requests/data/batch`）：非空数组；每项
  `features`（别名 `feature/x/vector/values/input/inputs`）为长度 `d=32` 的数值数组，
  不可含 NaN/Inf；`adapter`（别名 `adapter_name/adapter_id/line/line_name/line_id`）
  为已注册适配器名。
- `mac_budget`（别名 `mac_limit/macs_budget/max_macs/mac_cap`）：非负整数，可省略
  表示不限。
- `weight_bytes_budget`（别名 `weight_bytes_limit/bytes_budget/max_weight_bytes/
  weight_bytes_cap`）：非负整数（字节），可省略表示不限。
- `strategy`（别名 `compute/compute_mode/mode`）：`auto`（默认）/ `fused` /
  `lowrank`；也接受 `merge`、`lora`、中文 `融合/合并/低秩/自动` 等写法。

成功响应（字段摘录，完整真实响应见 `reports/demo_infer_response.json`）：

```json
{
  "ok": true,
  "logits": [[-1.9500, 2.5428, 3.2517, -2.8810, 5.9003, 1.2352]],
  "item_count": 19,
  "logit_dim": 6,
  "dtype": "float64",
  "base_version": "base-w-v1",
  "versions": {"line_assembly": "v1", "line_packaging": "v1", "line_rework": "v1"},
  "item_versions": ["v1", "..."],
  "macs": 6180,
  "weight_bytes_peak": 1536,
  "usage": {"macs": 6180, "mac_budget": 100000, "mac_within_budget": true,
            "weight_bytes_peak": 1536, "weight_bytes_budget": 65536,
            "weight_bytes_within_budget": true, "gemm_count": 7, "elapsed_ms": 0.34},
  "groups": [
    {"adapter": "line_assembly", "version": "v1", "count": 10, "rank": 4,
     "strategy": "fused", "macs": 2688, "weight_bytes_peak": 1536,
     "macs_fused": 2688, "macs_lowrank": 3440, "macs_actual": 2688}
  ],
  "plan": {"feasible": true, "total_macs": 6180, "weight_bytes_peak": 1536, "groups": []}
}
```

`logits` 行序与请求 `items` 完全一致（分组只用于计算，输出按下标回填）；
`item_versions[i]` 是第 `i` 条样本受理时使用的适配器版号。

错误响应（HTTP 状态码 + 结构化体，推理前拒绝）：

| HTTP | `error.code` | 触发条件 |
| --- | --- | --- |
| 400 | `BUDGET_INFEASIBLE` | 两项预算内无可行组合（消息含中文原因与核算明细） |
| 400 | `BAD_REQUEST` / `FEATURE_INVALID` | 请求体/字段不合法、特征长度不为 32、含 NaN/Inf |
| 400 | `WEIGHT_SHAPE_MISMATCH` | 替换 A/B 与 W 维度或秩不一致、含非有限值 |
| 404 | `ADAPTER_NOT_FOUND` | 引用未注册适配器或版本 |
| 409 | `VERSION_CONFLICT` | 显式版号已存在但权重不同 |
| 422 | `NON_FINITE_RESULT` | 输入/权重均有限，但 GEMM 或相加算出 NaN/Inf；auto 切换后仍失败或预算不足（见 §3.5，含产线/版号/环节/失败链/实际用量） |
| 500 | `INTERNAL_ERROR` | 兜底（堆栈写入服务日志） |

### 运维/管理接口

- `GET /health`：服务状态、W 形状/dtype、各适配器当前版号/秩/形状/版本列表。
- `GET /adapters`、`GET /adapters/{name}`：适配器清单与全部历史版本。
- `POST /admin/adapters/{name}/replace`（别名 `POST /adapters/{name}/replace`）：
  运行中替换适配器，请求体
  `{"A": [[...d×r...]], "B": [[...r×c...]], "rank": r?, "version": "可选"}`。
  不传 `version` 自动分配 `v2/v3/...`；可改变秩（如 r=4 → r=6）。新请求立即生效，
  在途批次不受影响；旧版本保留可复核。
- `POST /admin/adapters/{name}/activate/{version}`（别名
  `POST /adapters/{name}/activate/{version}`）：把当前生效版**切回一个已存在的
  历史版本**（不新建快照，用于运维回滚，例如非有限值演示后恢复样例 v1）；
  在途批次已钉住的快照不受影响。

## 5. 换版交错与并发语义

- 注册表用 `threading.RLock` 保护版本表；每次替换都拷贝并生成**不可变快照**
  （frozen dataclass + 自有 float64 数组），引擎对 W/A/B 只读，fused 路径只在新分配的
  `AB` 上原地加 W，绝不修改共享快照。
- `/infer` 与换版端点都是同步 `def`，由 Starlette 线程池执行，NumPy GEMM 期间
  释放 GIL，换版请求可与在途批次真正并行。
- 批次在解析后立即 `registry.pin(names)` 取得整套权重引用；规划用的秩/版号与引擎
  执行的快照做了一致性断言。
- 自测中的确定性交错（T12）使用 `d=1024,c=128,r=32,n=4096` 的大矩阵（主乘
  536,870,912 MAC），通过组开始回调确认替换发生在旧批 GEMM 结束之前，随后：
  旧批 logits 与**受理时 v1** 参考实现 `max_abs_err=0`、MAC 精确等于规划
  `541,065,216`；注册表当前版已切到 `v2(r=16)` 且 v1 保留；换版后的新批使用
  v2 并数值一致。另有 8 线程 × 8 批共 64 个 HTTP 并发批与 7 次持续换版交错压测，
  64/64 响应逐批按其返回版号重新核算，全部 `max_abs_err=0`。

## 6. 自测与实测结果

运行（自动拉起临时 uvicorn 子进程，结束自动清理）：

```bash
python scripts/generate_samples.py     # 若尚未生成 weights/
python scripts/selfcheck.py            # 263 项检查；结果写 reports/selfcheck_result.json
# 或对已运行的服务（例如 docker compose up 后）：
python scripts/selfcheck.py --base-url http://127.0.0.1:8000
```

本环境实测（Python 3.11.2，venv 内 NumPy 2.4.6 / FastAPI 0.165.2 / Uvicorn 0.56.0）：

- 自动拉起服务模式：**263/263 PASS（约 2.3s）**；对常驻服务（与 Compose 同启动
  命令）的 external 模式同样 **263/263 PASS（约 1.1s）**；
- 非有限值防护（T15a–T15j）关键实测（输入与权重均为有限值，仅量级巨大触发溢出）：
  - **混批回退**：8 条可溢出 `line_rework`（auto 先选 fused）+ 8 条正常
    `line_assembly` 交错成批；fused 在 `A@B(merge)` 产出 Inf 后立即停止，auto 用
    **同版快照**切 lowrank 重算该组，`line_assembly` 已算好**不重算**，整批原序
    logits 与独立参考实现 `max_abs_err=0`；失败尝试 384 MAC 计入，整批
    `usage.macs = 384 + 2144 + 正常组 MAC`，字节峰值仍为 `d·c·8=1536`；
  - **额度不足**：同混批预算设为恢复合计 `−1` 时返回 422
    `RECOVERY_MAC_BUDGET_EXCEEDED`，明细给出已耗 384、重算 2144、为未完成组预留的
    最小 MAC 与合计；预算恰为恢复合计（含等号）时 200 恢复且用量精确相等；
  - **显式不切换**：`strategy="fused"` 同样输入直接 422
    `EXPLICIT_STRATEGY_NO_SWITCH`，错误体含产线/版号/环节/实际用量且无 `logits`；
  - **两条路径都非有限**：极大特征（±1e308）使 fused 与 lowrank 主乘都溢出 →
    422 `ALT_PATH_ALSO_NON_FINITE`，`failure_chain` 记录两条路径各自的失败环节；
  - **加法阶段检测**：搜索到“三次 GEMM 全部有限、仅 `XW+=(XA)B` 相加溢出”的参数，
    引擎在相加后的闸门立即抛 `XW+=(XA)B(elementwise_add)`；
  - **字节闸门**：lowrank 失败后备选 fused 需 1536 字节而预算 1024 → 422
    `WEIGHT_BYTE_GATE_BLOCKS_FUSED`，不发起重算；
  - 8 线程并发各自跑可恢复批次，8/8 logits 与参考一致且 `macs==2528`，台账互不串扰。
- 两项额度限制的关键实测：
  - MAC 上限 `1919 < 本批最小核算 3668`（共同主乘下限 1920）→ HTTP 400
    `MAC_BUDGET_EXCEEDED`，消息含 `3,668` 与 `1,920`；预算设为精确值 `3668` →
    200 且 `usage.macs == 3668`；
  - 强制 fused + 字节上限 `1024 < 所需 1536` → HTTP 400
    `WEIGHT_BYTES_BUDGET_TOO_SMALL_FOR_FUSED`，消息给出 `1,536` 与 lowrank 替代核算；
  - auto + 字节上限 `1024` → 全部自动改走 lowrank，`weight_bytes_peak=0`，200；
  - 单组 n=16/r=4：字节上限 `1536` 时 auto 选 fused（MAC 3840 < lowrank 5504），
    实际峰值 `1536`；上限 `1535` 时回退 lowrank（5504，峰值 0）。
- 静态核对：`python -m compileall` 通过；`bash -n` 两个脚本通过；
  `docker-compose.yml` 经 PyYAML 解析含 `qc-lora-infer` 服务、`8000:8000` 端口与
  healthcheck；Dockerfile 基于 `python:3.11-slim-bookworm` 且以
  `uvicorn app.api:app` 启动。

更完整的逐项记录见 [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) 与
[`reports/selfcheck_result.json`](reports/selfcheck_result.json)。

## 7. 未完成项与已知限制（如实说明）

1. **Docker 未在本沙箱实际构建/启动**：环境内没有 `docker`/`docker compose` 二进制、
   没有 `/var/run/docker.sock`，当前用户也无 sudo/root。Compose 与 Dockerfile 已按
   标准编写并通过 YAML/语法/静态字段核对，容器内启动命令与本地实测命令完全一致
   （`uvicorn app.api:app --host 0.0.0.0 --port 8000`），但镜像构建与
   `docker compose up` 的端到端验证需在有 Docker 的环境执行
   （`docker compose up --build` 后跑 `bash examples/api_example.sh` 即可复验）。
2. 权重是**固定种子生成的确定性随机 float64 样例**，用于验证核算与推理链路，不是
   真实质检模型；接入真实 W/A/B 时替换 `weights/` 或调用换版接口即可，维度需满足
   `A:(d,r)`、`B:(r,c)` 与 W 对齐。
3. 换版状态保存在**单进程内存**中，服务重启后回到 `weights/` 的样例 v1；未做持久化、
   鉴权与多副本共享注册表（Compose 为单服务单进程；如需多 worker/多副本，可把注册表
   换成共享存储并在受理时做版本快照）。
4. 字节峰值口径按题目“额外完整权重矩阵”定义：统计 fused 路径物化的 `d×c` float64
   矩阵（本实现通过原地加 W 让 AB 与 W+AB 复用同一存储，峰值为 `d·c·8`）；不含共享
   W 本体、低秩因子 A/B、激活张量、JSON 载荷与解释器/BLAS 工作内存。
5. MAC 只统计密集 GEMM 的 `m×k×n`；逐元素运算不计入乘加预算（其开销在响应
   `elapsed_ms` 中体现）。失败尝试已完成的 GEMM 同样计入 MAC（题目要求），
   因此发生回退的成功批次 `usage.macs` 会大于纯规划值，差额见
   `usage.failed_attempt_macs`。
6. 非有限值检测是**逐算子**的（每次 GEMM/相加后立即 `np.isfinite`）；一旦某算子
   产出 NaN/Inf 即终止该路径，不尝试在同一路径内“跳过坏元素”继续。auto 的恢复只
   在**两条路径之间**切换一次（同版快照）；若另一路径也非有限或预算/字节闸门不放
   行，则整批 422 不出分，不做第二次切换或部分出分。
7. 尚未创建 git 提交（按约定仅在用户要求时提交）；全部交付物位于工作区未跟踪文件中，
   可直接 `git add` 后提交。
