# 接口与行为规格说明书 (`extruder_gelat_accum`)

## 1. 运行环境与依赖边界

- **语言版本**：Python 3.11+
- **依赖策略**：纯 Python 标准库（`sqlite3`、`http.server`、`dataclasses`、`argparse`、`unittest`、`math`、`json`、`hashlib`、`tracemalloc`、`threading`、`urllib` 等），严禁引入外部依赖包。
- **持久化存储**：SQLite WAL 模式（测试默认使用 `:memory:` 或临时目录，生产通过 `EXTRUDER_DB_PATH` 指定文件路径）。

## 2. 数据契约规格

### 2.1 原始模孔采样 (`RawBarrelSample`)

| 字段 | 类型 | 约束与说明 |
| --- | --- | --- |
| `sample_id` | `str` | 料批内唯一采样标识 |
| `lot_id` | `str` | 所属生产料批标识 |
| `barrel_zone` | `str` | 机筒区段编号（如 `BZ-FEED`、`BZ-COOK`、`BZ-SHEAR`） |
| `die_zone` | `str` | 模盘分区编号（如 `DZ-INNER`、`DZ-MID`、`DZ-OUTER`） |
| `hole_id` | `int` | 模孔序号 |
| `event_ts_ms` | `int` | 传感器采样事件毫秒时间戳 |
| `ingest_ts_ms` | `int` | 网关接入毫秒时间戳 |
| `gelatinization_pct` | `float` | 淀粉糊化度测值（支持高基线偏置） |
| `steam_moisture_pct` | `float` | 调质蒸汽水分测值 |
| `die_pressure_mpa` | `float` | 模头压力（MPa，非负） |
| `screw_torque_nm` | `float` | 螺杆扭矩（N·m，默认非负） |
| `screw_rpm` | `float` | 螺杆转速（RPM，非负） |
| `op_mode` | `str` | 工况标记，仅 `ACTIVE` 参与计算；`IDLE`/`PURGE`/`PAD` 强制掩码 |
| `is_valid` | `bool` | 硬件校验标记，`false` 强制掩码 |
| `species` | `str` | 料种标签（`AQUA` 高淀粉鱼料 / `LIVESTOCK` 高纤维畜料 / `UNSPECIFIED` 旧数据回退），缺省为 `UNSPECIFIED` |

### 2.2 因果水位与掩码过滤规则

1. `is_valid == False` 或 `op_mode != "ACTIVE"` 的样本记入 `masked_sample_ids`，贡献严格为 `0`。
2. 任一数值字段非有限（`NaN`/`Inf`）、小于等于 `sentinel_floor`（默认 `-900.0`）或存在非法负值时，记入 `masked_sample_ids`。
3. `event_ts_ms > watermark_ts_ms` 的样本视为未来窗口泄漏，记入 `future_rejected_ids` 并从当前窗口剔除。
4. `event_ts_ms < watermark_ts_ms - max_lateness_ms` 的样本记入 `late_flagged_ids` 以便审计与按需撤回。
5. 重复规范键按幂等去重策略忽略后续重复项，记入 `duplicate_dropped_ids`。

### 2.3 梯度输出与数值精度不变量

- 控制梯度维度固定为 4 维：`(feed_rate, steam_valve, screw_rpm, die_temp)`。
- 在相同 `watermark_ts_ms` 与相同激活 `ExtrudeRuleVersion` 下，以下六种执行模式的最终控制增量与中心化区段统计最大绝对误差必须满足 `<= 1e-12`：
  1. `full_batch`（全批单次输入）
  2. `single_record`（逐条流式输入）
  3. `micro_batch`（变长微批切分输入）
  4. `shuffled_order`（任意随机重排输入）
  5. `multi_shard`（按模孔区段分片并行归约后合并）
  6. `padded_masked`（混入 `PAD`/`PURGE`/`NaN`/哨兵掩码行）
- 迟到料批撤回后，剩余累积控制增量与未提交该料批时的参考结果最大绝对误差必须满足 `<= 1e-12`。
- **多料种隔离**：异料混批中，各料种的分区对齐产出（权重、平均梯度、摘要）必须与将该料种单独作为整批输入时的结果逐位一致（`<= 1e-12`，摘要相等）；高淀粉鱼料与高纤维畜料之间不得出现糊化/水分串扰。掩码与隔离样本对任一料种的贡献严格为 `0`。
- **影子配方隔离**：灰色试行新配方时，生产累积器的 `step_count` 与 `cumulative_params` 必须逐位不变；影子累积在独立 `version_id` 槽位完成，不并入生产槽位。
- **换方裁决**：长窗（低废料、换产期长）与快切（换产快、易混料）策略须经加权裁决，超限混料风险一律硬性拦截并降级；裁决须带稳定摘要并落库留存凭据。

## 2.4 换方策略裁决规格

`changeover_arbiter` 对每个候选按 `waste_weight * waste_segments + changeover_weight * (changeover_ms / max_changeover_ms) + mix_risk_weight * mix_risk` 计算越界代价并取最小者，其中：

- `mix_risk > max_mix_risk`（默认 `0.35`）或 `changeover_ms > max_changeover_ms`（默认 `900000`）的候选被硬性淘汰；
- 全部候选均不可行时，回退选择混料风险最低者并标记 `feasible=false`，绝不返回空裁决；
- 裁决记录 `strategy`、`window_ms`、`waste_segments`、`changeover_ms`、`mix_risk`、`scores`、`disqualifications`、`rationale` 与 `digest`，写入 `changeover_decisions` 表并可经 `GET /api/v1/extruder/audit` 追溯。

## 3. CLI 子命令规格

| 子命令 | 参数 | 输出与退出码 |
| --- | --- | --- |
| `demo` / `run` | `--count`、`--seed`、`--db` | 输出 JSON 诊断摘要（含六态最大偏差、激活版本、隔离计数、水位与检查点摘要），全部通过返回 `0` |
| `bench` | `--items`、`--batches`、`--seed` | 输出 JSON 基准报告（吞吐量、P95 微批时延、`tracemalloc` 峰值内存与增长比），返回 `0` |
| `fault-replay` / `fuzz` | `--seed` | 验证六态对拍、乐观锁冲突拦截、版本回滚暂存隔离、迟到料批撤回等价、料种隔离、影子隔离与换方裁决一致性，全部通过返回 `0` |
| `accept` | `--seed`、`--count` | 多料种换方两项验收：异料混批各产出对齐独立整批 + 换方策略裁决并留凭据，全部通过返回 `0` |
| `serve` | `--host`、`--port`、`--db` | 启动标准库多线程 HTTP 服务，直至收到中断信号 |

## 4. HTTP API 规格

所有响应均为 `application/json; charset=utf-8`：

- `GET /healthz` -> `200 OK`：`{"status": "ok", "service": "extruder_gelat_accum", "active_version": "...", "version_seq": 1}`
- `GET /routes` -> `200 OK`：返回前缀 `/api/v1/extruder` 与全部路由元数据列表。
- `POST /api/v1/extruder/lots` -> `200 OK` / `400 Bad Request` / `409 Conflict`：
  - 请求体：`{"lot_key": "...", "watermark_ts_ms": 1735000000000, "samples": [...], "finalize": true, "expected_version_seq": 1}`
  - 同一 `lot_key` 重复提交返回 `already_committed: true`，不会重复累积梯度。
- `GET /api/v1/extruder/ledger` -> `200 OK`：返回当前激活规则版本、全部历史版本列表、累积器状态与最近水位。
- `GET /api/v1/extruder/audit?limit=10` -> `200 OK`：返回 SQLite WAL 账本提交数、撤回数、最新快照、影子版本、最近料批明细与最近换方裁决记录。
- `POST /api/v1/extruder/rollback` -> `200 OK` / `404 Not Found` / `409 Conflict`：
  - 请求体：`{"target_version_id": "cond-v1", "expected_version_seq": 2}`
  - 版本序号不匹配返回 `409 Conflict`；目标版本不存在返回 `404 Not Found`。
- `POST /api/v1/extruder/shadow` -> `200 OK` / `400 Bad Request`：
  - 请求体：`{"lot_key": "...", "watermark_ts_ms": ..., "trial_rule": {...}, "samples": [...]}`
  - 返回影子评估：`production_untouched`、`shadow_isolated`、`shadow_applied_delta`、生产步次等。
- `POST /api/v1/extruder/changeover` -> `200 OK` / `400 Bad Request`：
  - 请求体：`{"lot_key": "..."}`（省略候选则使用内置长窗/快切对照）或 `{"lot_key": "...", "candidates": [{...}]}`
  - 返回 `decision`（含策略、评分、淘汰原因、摘要）与已落库的 `record`。
- 未匹配路径一律返回 `404 Not Found`：`{"error": "not_found", "method": "...", "path": "..."}`。

## 5. 二期演进兼容要求

后续引入动态微批打包、灰度双版本影子累积与自适应区段降权时，必须保证：
- 既有 `/api/v1/extruder/*` 请求与响应字段向后兼容；
- 影子版本的累积与回滚不得修改主激活版本的 `step_count` 与 `cumulative_params`；
- 增量对账快照必须维持 O(N) 流式内存上界，不得在内存中常驻原始历史采样列表。
