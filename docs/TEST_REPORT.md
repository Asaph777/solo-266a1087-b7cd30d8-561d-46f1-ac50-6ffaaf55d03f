# 实测报告：QC LoRA 混批推理服务

- 日期：2026-12-08（在 2026-12-07 基线 247 项之上新增非有限值防护 T15 系列）
- 环境：Debian 12（Linux 6.8，x86_64），Python 3.11.2（系统解释器仅标准库）；
  实测 venv：NumPy 2.4.6、FastAPI 0.165.2、Uvicorn 0.56.0、Pydantic 2.14.4、PyYAML 6.0.4。
- 运行方式：`scripts/selfcheck.py` 自动在 `127.0.0.1:18080` 拉起
  `uvicorn app.api:app` 子进程；另以 `--base-url` 对**全新启动**的常驻服务
  （与 `Dockerfile` 的 CMD 相同的启动命令）复跑。
- 结论：**全套自测 263/263 PASS**（自动拉起 2.3s / 外部常驻全新服务 1.1s），
  退出码 0；原 247 项全部保持通过，新增 16 项 T15 非有限值防护检查全部通过。

原始证据：

- `reports/selfcheck_final.log`：交付前最终一轮自动拉起（263 项逐条结果）；
- `reports/selfcheck_external_run.log`：对全新常驻服务的全量 external 复跑（263 项）；
- `reports/selfcheck_result.json`：结构化结果（检查名/是否通过/明细）；
- `reports/api_example_transcript.log`：`examples/api_example.sh` 完整走查输出（含
  `CLIENT_OK nonfinite`）；
- `reports/demo_infer_response.json`：`examples/sample_request.json` 的真实响应；
- `reports/nonfinite_recovery_response.json`：auto 混批回退**成功**的真实 200 响应
  （`recovered=true`，`usage.macs=2528`，含失败尝试 384）；
- `reports/nonfinite_error_response.json`：显式 fused 不切换的真实 422 结构化错误；
- `reports/nonfinite_budget_blocked.json`：额度不足无法恢复的真实 422（含预留核算）。

## 1. 自测矩阵（脚本 `scripts/selfcheck.py`）

| 组 | 检查内容 | 结果与关键实测 |
| --- | --- | --- |
| 权重加载 | `weights/W.npy` 为 `(32,6) float64`；三条线 v1 秩 4/8/2；manifest 齐全 | PASS |
| 服务启动 | 自动拉起 uvicorn 并通过 `/health`；外部 `--base-url` 模式同样通过 | PASS |
| T2 交错混批 | 10 条样本按 `packaging/assembly/rework/...` 交错、跨 3 线、双预算宽松、auto | 200；`logits=(10,6)`；与独立参考实现 `max_abs_err=0.000e+00`；实际 MAC 3668 = 三组之和；字节峰值 0（小 n 时 auto 选 lowrank） |
| T3 MAC 额度 | 预算 = 共同主乘下限 `10*32*6-1 = 1919` | HTTP 400 `BUDGET_INFEASIBLE` / `MAC_BUDGET_EXCEEDED`；中文原因含核算值 `3,668` 与下限 `1,920`；规划器与 `handle_infer` 直调均在引擎前抛错 |
| T4 MAC 边界 | 预算精确等于 auto 最小组合 `3668` | 200；`usage.macs == plan.macs == 3668`；数值复核 `max_abs_err=0` |
| T5 兼容性 | 别名 `max_macs/max_weight_bytes/mode`、`samples[].x/adapter_name`、`POST /score`；省略预算 | 均 200 |
| T6 字节额度（拒绝） | 强制 `strategy=fused`，`weight_bytes_budget=1024 < 所需 1536` | HTTP 400 `WEIGHT_BYTES_BUDGET_TOO_SMALL_FOR_FUSED`；消息给出 `1,536` 字节需求、原因与 lowrank 替代核算 |
| T7 字节额度（回退） | auto + 字节上限 1024 | 200；三组全部 `lowrank`；`weight_bytes_peak=0`；数值一致 |
| T8 字节边界 | 单组 16 条 assembly（r=4）：上限 `1536` 与 `1535` | `1536`（含等号）→ 选 fused，MAC=3840（< lowrank 5504），峰值 1536；`1535`（差 1）→ 回退 lowrank，MAC=5504，峰值 0；两路数值均 `max_abs_err=0` |
| T9 错误输入 | 未知适配器；特征长度 31；特征含 NaN | 分别 404 `ADAPTER_NOT_FOUND`（修复 `pin()` 后不再 500）、400 `FEATURE_INVALID`、400 `FEATURE_INVALID` |
| T10 换版/换秩 | `line_assembly` 替换为 r=6（A `(32,6)`、B `(6,6)`）；版本历史；秩不匹配替换 | 替换 200 得 `v2`；`/adapters/...` 版本含 `v1,v2`；新批使用 v2 且数值一致（MAC 2100）；`A(32,3)+B(5,6)` 秩矛盾 → 400 `WEIGHT_SHAPE_MISMATCH` |
| T11 并发交错压测 | 8 线程 × 8 批 = 64 个 HTTP 混批（每批 24 条、含 assembly+packaging），同时另一线程持续换版 7 次（秩 5/3/9/4/6/2/7/1…） | 64/64 返回 200；每批按响应版号从本地保留的对应版权重重算，**64/64 `max_abs_err=0`**；响应中出现 v2–v9 共 8 个 assembly 版号；MAC/字节台账逐批与规划一致 |
| T12 确定性换版交错 | 进程内大矩阵 `d=1024,c=128,r=32,n=4096` fused（主乘 536,870,912 MAC）；组开始回调后、组结束前替换为 `v2(r=16)` | 替换时工作线程仍存活、替换时刻早于组结束时刻；旧批结果与受理时 v1 参考 `max_abs_err=0`、`macs=541,065,216` 与规划精确相等；当前版=v2 且 v1 快照保留；换秩后新批（r=16）与 v2 参考 `max_abs_err=0`、MAC=10,485,760 |
| T13 示例客户端 | 用系统 `/usr/bin/python3`（无 numpy/fastapi）运行 `examples/client.py` 与 `--budget-demo` | 退出 0，输出 `CLIENT_OK infer` / `CLIENT_OK budget`；两项额度演示的 400/回退行为符合预期 |
| T14 容器交付物静态核对 | 解析 `docker-compose.yml`、检查 Dockerfile、requirements | Compose 含 `qc-lora-infer`、`8000:8000`、build、healthcheck；Dockerfile 基于 `python:3.11-slim` 且启动 `uvicorn app.api:app`；依赖清单含 numpy/fastapi/uvicorn 精确版本 |
| T15 非有限值防护（16 项，详见 §6） | 输入与权重均为有限值，仅量级巨大触发 float64 溢出/NaN | T15a 混批 auto 同版快照回退成功且原序数值 `max_abs_err=0`；T15b 显式路径 422 不切换；T15c/d 额度不足拒绝与边界放行；T15e/f 混批已算组不重算 + 为未完成组预留预算；T15g 两路径皆非有限的失败链；T15h 相加阶段闸门；T15i 字节闸门；T15j 状态码为 422 非 500；另含 3 项前置与 2 项回滚检查，**16/16 PASS** |

## 2. 样例请求实测（`examples/sample_request.json`，19 条 / 3 线）

干净 v1 服务上的真实核算（`reports/demo_infer_response.json`）：

| 组 | n | r | auto 选择 | MAC（= m×k×n 逐项） | 额外完整权重峰值 |
| --- | --- | --- | --- | --- | --- |
| line_assembly | 10 | 4 | fused | `32·4·6 + 10·32·6 = 768 + 1920 = 2688` | 1536 B |
| line_packaging | 6 | 8 | fused | `32·8·6 + 6·32·6 = 1536 + 1152 = 2688` | 1536 B |
| line_rework | 3 | 2 | lowrank | `3·32·6 + 3·32·2 + 3·2·6 = 576+192+36 = 804` | 0 B |
| 整批 | 19 | — | 混合 | **6180**（7 次 GEMM） | **1536 B**（批峰值，非求和） |

服务端计时约 0.34 ms（含三次组计算，本机空闲）；`usage.mac_within_budget=true`、
`weight_bytes_within_budget=true`。

## 3. 走查脚本实测（`examples/api_example.sh`）

在 8000 端口常驻服务上完整执行，退出码 0，末尾打印 `API_EXAMPLE_OK`
（完整输出 `reports/api_example_transcript.log`）：

1. `GET /health` 返回 W `[32,6] float64` 与三条线 v1；
2. `POST /infer` 用 `sample_request.json` 返回 19 条原序 logits 与上表核算；
3. `client.py --replace-demo` 显式版号 `demo-r5`（秩 5）替换 assembly，随后 4 条
   新批返回 `versions={"line_assembly":"demo-r5"}`、lowrank MAC=1528
   （`4·32·6 + 4·32·5 + 4·5·6 = 768+640+120`）；
4. `client.py --budget-demo`：`mac_budget=1` → HTTP 400 `BUDGET_INFEASIBLE`；
   强制 fused + 1024 字节 → HTTP 400 且原因含 1,536；auto + 1024 → HTTP 200、
   三组全 lowrank、峰值 0。
5. `client.py --nonfinite-demo`（新增，纯标准库可运行）：替换“有限但巨大”的 r=2
   权重使 fused `A@B` 溢出 → auto 同版快照切 lowrank 恢复（2528 MAC，含失败 384）；
   显式 fused → 422 不切换；预算 1920 → 422 额度不足；预算 2528 → 边界放行；
   最后 `activate/v1` 回滚，输出 `CLIENT_OK nonfinite`。

## 4. 修复过程中发现并已修复的问题（首轮 158/163 → 最终 247/247）

1. `WeightRegistry.pin()` 对未知适配器名直接下标访问，抛 `KeyError` → 裸 500；
   已改为抛出 `AdapterNotFound`（HTTP 404），T9a 复测通过。
2. 强制 fused 且字节不足的拒因中，lowrank 替代 MAC 合计误算为 0（分支未填充
   `group_plans`）；已改为直接由各组规格计算，现给出正确替代值（样例批 7,600 /
   换版后 8,360 等，均与公式一致）。
3. 新增全局 `Exception` 处理，未预期错误返回结构化 500 并写堆栈到服务日志。
4. 自测断言自身的两处格式问题（千分位 `1,920/1,536` 与 `details.reason` 字段位置）
   已修正；T11 并发强度由 36 批/3 次换版加强为 64 批/7 次换版。

## 5. 未覆盖 / 受限项

- 本沙箱无 Docker 二进制与守护进程、无 root/sudo，**未实际执行
  `docker compose up --build`**；容器相关仅完成 YAML 解析、Dockerfile/脚本语法与
  启动命令一致性核对。建议在有 Docker 的环境执行
  `docker compose up --build` 后运行 `bash examples/api_example.sh` 做最终验收。
- 未做真实模型精度评估（权重为确定性随机样例）；未做压测/性能基准与鉴权。

## 6. 非有限值防护（T15）实测明细

触发方式：通过换版接口注入**元素全部有限**但量级巨大（±1e200）的 A/B，或注入
±1e308 的有限特征，使 float64 在指定算子溢出；`np.seterr(over/invalid=ignore)`
屏蔽告警，所有非有限值改由引擎的 `np.isfinite` 闸门显式处置。

| 编号 | 场景 | 实测结论 |
| --- | --- | --- |
| T15a | auto，8 条 r=2 小特征，fused `A@B` 溢出、lowrank 全程有限 | 200，`recovered=true`，planned=fused→final=lowrank，版号不变；失败尝试 384 + 重算 2144 = `usage.macs 2528`，`failed_attempt_macs=384`；logits 与独立 lowrank 参考**逐元素相等** |
| T15b | 同输入显式 `strategy=fused` | **422** `NON_FINITE_RESULT`，`recovery.reason=EXPLICIT_STRATEGY_NO_SWITCH`；`failed_group` 含产线/版号/环节 `A@B(merge)`；`actual_usage.macs=384`；响应无 `logits` |
| T15c | auto 但 `mac_budget=1920`（只够原 fused 规划） | 422 `RECOVERY_MAC_BUDGET_EXCEEDED`；明细：已耗 384 + 重算 2144 + 预留 0 = 2528 > 1920 |
| T15d | `mac_budget=2528`（恢复合计，含等号） | 200 恢复成功，`usage.macs=2528`，`mac_within_budget=true` |
| T15e | 混批：8 条可溢出 rework 与 8 条正常 assembly 交错 | 200；rework 切 lowrank、assembly 保持 fused 且 `failed_attempts=[]`（**不重算**）；原序 logits 与参考逐元素相等；字节峰值 1536；MAC = 384 + 2144 + assembly 实际值 |
| T15f | 同混批紧张预算 | 预算=恢复合计−1 → 422，`remaining_groups_minimum_macs` 为 assembly 最小 MAC；预算=合计 → 200，差 1 拒绝/等值放行 |
| T15g | ±1e308 特征，fused 与 lowrank 主乘都溢出 | 422 `ALT_PATH_ALSO_NON_FINITE`；`failure_chain` 含 fused、lowrank 两条路径各自环节；整批无 logits |
| T15h | 网格搜索到三次 GEMM 全有限、仅 `XW+=(XA)B` 相加溢出 | 引擎在相加后闸门立即抛 `XW+=(XA)B(elementwise_add)`，不再回填 |
| T15i | n=1（auto 选 lowrank）极大特征，备选 fused 需 1536 B 而预算 1024 | 422 `WEIGHT_BYTE_GATE_BLOCKS_FUSED`，重算前即被字节闸门拦下 |
| T15j | 显式 lowrank 同样输入 | 422（确认非有限结果是 **422 而非 500**，不再走兜底 `INTERNAL_ERROR`） |

并发补充（进程内引擎级）：8 线程各自构造可恢复批次并发执行，8/8 的 logits 与独立
参考一致、`macs` 均为 2528，证明每批独立 `BatchExecutor` 的台账互不串扰。
