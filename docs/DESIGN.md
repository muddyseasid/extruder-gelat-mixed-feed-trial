# 系统架构设计文档 (`extruder_gelat_accum`)

## 1. 背景与核心问题

饲料双螺杆膨化机在连续生产中，调质器蒸汽水分、机筒各区段温度与模孔压力的波动会直接反映为淀粉糊化度偏差。产线边缘采集节点按区段与模孔分片上报采样批次，常遇到以下四类工程难题：

1. **切批与乱序导致的梯度漂移**：同一生产窗口的数据在离线合批回放、在线微批流入、逐条流式推理或按模孔区段分片并行归约时，普通浮点顺序累加会因舍入误差累积与批内统计依赖产生可观测偏移。
2. **极端传感器读数与高基线偏移**：连续累计型红外糊化度传感输出常带有大基线偏置；同时清机（`PURGE`）、空转（`IDLE`）、填充位（`PAD`）及断线哨兵值（如 `-999.0`）会混入有效批内；爆孔或堵模时的异常尖峰分值容易触发指数运算上溢或下溢。
3. **跨窗口时间泄漏**：带有未来时间戳的时钟偏移样本若混入当前窗口统计，会破坏在线控制决策的因果边界。
4. **规则热切换与迟到料批修正**：调质蒸汽配方升级或紧急回滚时，若旧版本尚未结算的微批暂存梯度未被隔离，或迟到错误料批撤回不精确，会导致螺杆扭矩控制量出现跨版本污染。

## 2. 模块分层与单向依赖拓扑

系统由 7 个独立子包构成严格有向无环图（DAG），所有跨模块调用均通过各子包公开门面（`__init__.py`、`schemas.py`、`facade.py`）完成：

```text
Layer 0 (基础契约与状态):
  ├── extrude_ver_ledger     (SQLite WAL 规则版本、料批幂等提交与快照账本)
  └── barrel_lot_intake      (机筒采样接入、因果水位过滤、掩码隔离与规范键排序)

Layer 1 (特征归一化):
  └── starch_moisture_norm   --> barrel_lot_intake, extrude_ver_ledger

Layer 2 (离群围栏与权重):
  └── puff_outlier_fence     --> starch_moisture_norm, extrude_ver_ledger

Layer 3 (分片归约):
  └── dieplate_shard_sum     --> puff_outlier_fence, extrude_ver_ledger

Layer 4 (梯度累积与调度):
  └── screw_torque_accum     --> dieplate_shard_sum, extrude_ver_ledger

Layer 5 (多态验证与基准):
  └── gelat_parity_probe     --> 以上全部 6 个子包

顶层编排:
  pipeline.py / http_api.py / cli.py / __main__.py
```

### 激活规则版本的跨模块传播

`extrude_ver_ledger` 中唯一激活的 `ExtrudeRuleVersion`（包含 `gelat_baseline`、`moisture_baseline`、`gelat_scale`、`moisture_scale`、`outlier_z_limit`、`softmax_temp`、`torque_clip_norm`、`decay_factor`）依次传播至下游 5 个子包：

1. `starch_moisture_norm` 使用基线与缩放尺度计算与切批粒度无关的标准化特征和中心化锚点；
2. `puff_outlier_fence` 使用 `outlier_z_limit` 与 `softmax_temp` 执行爆孔判定与可靠度加权；
3. `dieplate_shard_sum` 在每个分片信封上绑定 `version_id` 并拒绝跨版本合并或撤回；
4. `screw_torque_accum` 按 `version_id` 维护物理隔离的暂存槽位，并应用对应版本的 `torque_clip_norm` 与 `decay_factor`；
5. `gelat_parity_probe` 在指定规则版本下验证六种执行拓扑与故障回放的端到端一致性。

## 3. 核心数值对齐机制

### 3.1 高基线中心化二阶矩归约

在 `starch_moisture_norm` 中，各模孔区段的统计量不直接对原始大基线读数做平方和展开，而是统一减去参考锚点后再以双分量误差补偿配对累加一阶与二阶偏置和；跨分片合并时通过精确的锚点重平移公式（`merge_zone_moments`）完成结合律合并。由此同时规避大偏移量有效数字抵消，并保证单条、微批、分片与合批均值方差高度一致。

### 3.2 极端分值防上下溢加权

在 `puff_outlier_fence` 中：

- 单个模孔的可靠度权重采用分段数值稳定逻辑斯谛函数（按正负号分支规避指数爆炸），在 `±5000` 边界值上仍输出有界有限结果；
- 区段级相对权重分布与跨分片配分状态合并均先减去当前最大缩放分值并对低于 `-700.0` 的差值截断归零，既杜绝指数上溢，又防止全员下溢引发的 `0/0` 畸变。

### 3.3 规范键平衡二叉树双分量归约

`dieplate_shard_sum` 为每条有效样本构建确定性总序规范键 `event_ts_ms|die_zone|hole_id|sample_id`。分片内与分片间归约先按规范键排序，再沿平衡二叉树逐层执行无误差双分量加法（`hi, lo` 保留低位舍入余项）。该设计带来三项关键性质：

- 任意输入重排、任意微批切分、任意多模孔区段分片归约结果最大差异低于 `1e-12`；
- 掩码样本与隔离爆孔样本权重与梯度贡献严格为零；
- 迟到或误报料批可通过精确双分量减法（`dd_sub`）从暂存状态中可逆扣除，无需缓存全量历史样本明细，内存占用保持线性 O(N) / 暂存 O(1)。

## 4. SQLite WAL 事务与版本回滚隔离

`extrude_ver_ledger` 在文件模式下开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA synchronous=NORMAL`，全部写操作包裹在 `BEGIN IMMEDIATE` 显式事务中：

- **乐观锁并发保护**：版本升级、回滚与料批提交均校验 `expected_version_seq`，若检测到并发写入已推进版本序号则立即回滚事务并抛出 `LedgerConflictError`（HTTP 409）。
- **幂等料批提交**：`lot_commits` 以 `lot_key` 为主键，重复投递同一料批直接返回既有提交回执，绝不重复叠加梯度。
- **回滚隔离**：版本切换或回滚时，`ScrewTorqueAccumulator.switch_rule(..., reset_staged=True)` 清空切出版本未结算的暂存微批缓冲，并按 `version_id` 隔离各版本参数与步数状态。

## 5. 二期演进挂钩设计

1. **动态长度微批打包对齐**：可在 `barrel_lot_intake` 输出后新增跨料批自适应打包策略，按规范键时间窗切分并复用 `merge_shard_envelopes` 完成一致归约。
2. **双版本灰度影子回滚隔离**：`ScrewTorqueAccumulator` 已采用按 `version_id` 索引的独立状态槽位，二期只需在 `ExtrudeVersionLedger` 增加 `shadow_version_id` 字段即可让影子配方并行累积并与生产配方实时对拍。
3. **自适应离群区段降权与增量对账快照**：`PuffOutlierFence` 与 `torque_snapshots` 已留存区段隔离清单与检查点摘要，二期可基于滑动窗口隔离率动态调整区段权重衰减，并按固定步长生成增量对账快照。
