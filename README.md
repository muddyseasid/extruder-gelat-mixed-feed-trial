> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 饲料膨化机模孔糊化度微批梯度累积与重排等价引擎 (`extruder_gelat_accum`)

面向水产与畜禽饲料膨化产线的纯 Python 3.11 标准库后端服务。系统针对机筒分段喂料与模孔淀粉糊化度采样批次，完成因果水位过滤、高基线中心化缩放、膨化爆孔离群隔离、多模孔区段规范键二叉树归约与螺杆扭矩微批梯度累积，在逐条流式、微批切分、合批处理、乱序重排、多区段分片与清机掩码填充六类拓扑下维持严格数值等价。系统进一步支持高淀粉鱼料与高纤维畜料的多料种隔离混批（各料种产出与独立整批严格对齐、糊化不串扰）、冷切长段废料与换方策略裁决（长窗低废料 vs 快切防混料，裁决落库留凭据），以及新配方灰度影子试行（不污染生产扭矩步次与累计参数）。

## 快速启动与本地验证

项目零第三方依赖，仅依赖 Python 3.11 标准库，可直接在本地运行全量单元测试与命令行工具：

```bash
# 1. 运行全量单元测试（93 项用例，纯内存执行）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本地已安装 pytest，也可直接运行
pytest -q

# 3. 运行合成膨化料批端到端演示与六态数值对拍
PYTHONPATH=src python3 -m extruder_gelat_accum.cli demo --count 48 --seed 9908

# 4. 运行流式吞吐、P95 时延与 tracemalloc O(N) 内存基准测试
PYTHONPATH=src python3 -m extruder_gelat_accum.cli bench --items 800 --batches 16

# 5. 运行故障回放（六态对拍 + 乐观锁冲突 + 版本回滚隔离 + 迟到料批撤回）
PYTHONPATH=src python3 -m extruder_gelat_accum.cli fault-replay --seed 9908

# 6. 多料种换方两项验收（异料混批各产出对齐独立整批 + 换方策略裁决并留凭据）
PYTHONPATH=src python3 -m extruder_gelat_accum.cli accept --count 48 --seed 9908

# 7. 本地启动标准库 HTTP API 服务
PYTHONPATH=src python3 -m extruder_gelat_accum.cli serve --host 127.0.0.1 --port 8000
```

## 架构设计与模块划分

`src/extruder_gelat_accum/` 按严格无环依赖关系划分为 10 个物理独立子包，每个子包均通过 `schemas.py` 与 `facade.py` 暴露稳定接口，并由顶层 `pipeline.py`、`http_api.py` 与 `cli.py` 编排：

- `extrude_ver_ledger`：SQLite WAL 调质蒸汽规则账本，维护 `extrude_versions`、`lot_commits`、`torque_snapshots` 与 `changeover_decisions` 四张表，提供 `BEGIN IMMEDIATE` 乐观锁版本切换、料批幂等提交、迟到料批撤回、版本回滚、影子版本挂载与换方裁决凭据落库。
- `barrel_lot_intake`：膨化机筒分段喂料与模孔采样接入网关，执行因果水位截断（拦截未来时间戳样本）、空转/清机/填充/哨兵值掩码隔离、料种标签规范化，以及确定性规范键排序。
- `feed_species`：高淀粉鱼料（`AQUA`）与高纤维畜料（`LIVESTOCK`）料种标定解析器，按激活规则版本投影出各料种独立的糊化/水分基线与缩放，保证异料混批中各料种糊化与缩放不串扰。
- `starch_moisture_norm`：高基线淀粉糊化度与蒸汽水分中心化二阶矩归约与缩放，防范大偏移量下的有效数字抵消，并内置零方差与空区段保护。
- `puff_outlier_fence`：膨化爆孔与糊料异常漂移检测器，采用最大值平移指数归一与边界安全的逻辑斯谛可靠度权重，防范极端分值上下溢并将离群模孔隔离为零贡献。
- `dieplate_shard_sum`：多模孔区段分片规范键平衡二叉树归约器，通过高低双分量误差补偿配对累加保证跨切批/乱序/分片严格一致，并支持可逆的迟到料批减法撤回；提供稳定的信封摘要用于跨料种对齐校验。
- `screw_torque_accum`：螺杆转速与扭矩微批梯度累积器，在有界 O(1) 暂存内存内完成 L2 范数限幅、步次指数衰减调度，以及规则版本切换/回滚时的陈旧暂存区隔离。
- `shadow_recipe`：新配方灰度影子试行器，在独立 `version_id` 槽位并行累积试验配方，验证生产累积器步次与累计参数零污染，并输出与生产配方的子步偏差。
- `changeover_arbiter`：冷切废料与换方策略裁决器，在长窗（低废料、换产期拉长）与快切（换产快、易混料）之间按废料段数、换产时长与混料风险加权裁决，硬性拦截超限混料风险。
- `gelat_parity_probe`：逐条/微批/合批/乱序/分片/掩码六态对拍器、料种隔离对拍、故障回放验证器与 `tracemalloc` 流式内存基准探针。

完整设计决策与协议约定见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口说明

服务默认监听 `8000` 端口，业务路由前缀为 `/api/v1/extruder/`：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 进程健康状态与当前激活调质规则版本检查 |
| `GET` | `/routes` | 查询已注册的全部 HTTP 路由清单 |
| `POST` | `/api/v1/extruder/lots` | 接入并校准单批模孔采样，幂等落库并输出扭矩控制增量 |
| `GET` | `/api/v1/extruder/ledger` | 查询规则版本目录、激活版本及当前累积器状态 |
| `GET` | `/api/v1/extruder/audit` | 查询 WAL 账本提交/撤回计数、最新快照、影子版本与近期料批/换方记录 |
| `POST` | `/api/v1/extruder/rollback` | 基于乐观锁版本号原子回滚调质规则并隔离陈旧累积器 |
| `POST` | `/api/v1/extruder/shadow` | 在隔离影子槽位试行新配方，验证生产扭矩步次零污染 |
| `POST` | `/api/v1/extruder/changeover` | 裁决长窗/快切换方策略并落库留存裁决凭据 |

## 多料种换方与影子配方（本期已落地）

- **异料混批隔离**：`feed_species` 对高淀粉鱼料（`AQUA`）与高纤维畜料（`LIVESTOCK`）分别标定糊化/水分基线与缩放，`pipeline` 逐料种独立归一化、围栏、归约后再合并；各料种分区产出与单独整批输入逐位一致（偏差 `<= 1e-12`、摘要相等），料种间无糊化串扰。
- **冷切废料与换方裁决**：`changeover_arbiter` 按废料段数、换产时长与混料风险加权裁决长窗 / 快切策略，硬性拦截超限混料风险；裁决与评分、淘汰原因、稳定摘要一并落库，可经 `GET /api/v1/extruder/audit` 追溯。
- **灰度影子试行**：`shadow_recipe` 在独立槽位试行新配方，校验生产累积器 `step_count`/`cumulative_params` 零污染；`POST /api/v1/extruder/shadow` 暴露该能力。
- **验收**：`accept` 子命令一次性验证"异料混批各产出对齐独立整批"与"换方裁决并留凭据"两项，`fault-replay` 亦覆盖料种隔离、影子隔离与换方一致性。

## 二期演进扩展点

在保持当前全部接口与数值不变量稳定的前提下，架构已为二期扩展预留清晰边界：

1. **动态微批打包对齐**：在 `barrel_lot_intake` 与 `dieplate_shard_sum` 之间扩展跨多料批可变长度微批打包器，维持规范键区间切分等价。
2. **灰度双版本影子回滚隔离（已落地）**：`extrude_ver_ledger` 已挂载 `shadow_version_id`，`shadow_recipe` 在独立槽位并行累积；后续可将影子评估结果自动接入生产升版决策。
3. **自适应离群区段降权与增量对账快照**：在 `puff_outlier_fence` 与 `extrude_ver_ledger` 上扩展按模孔区段健康度动态调整降权斜率并落盘增量对账检查点。
4. **换方策略闭环（已落地）**：`changeover_arbiter` 已打通加权裁决与凭据落库；后续可结合实时隔离率与历史换方记录自适应调整 `ChangeoverPolicy` 权重。

## 容器化部署（可选）

如需以容器方式运行 HTTP 服务，可使用项目内置的精简 Python 3.11 镜像配置（宿主机 `18457` 端口映射到容器 `8000` 端口）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18457/healthz
```
