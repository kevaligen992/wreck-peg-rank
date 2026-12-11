# 数据契约与接口规范

## 1. 领域实体与字段约束

### 1.1 舱木样件与 PEG 候选方案 (`TimberPlanRecord`)

| 字段 | 类型 | 物理含义与边界 |
| :--- | :--- | :--- |
| `specimen_id` | `str` | 沉船舱木样件唯一编号（空字符串视为填充空槽） |
| `plan_code` | `str` | PEG 加固方案编码（如 `PEG-400-A`、`PEG-1500-B`） |
| `tank_slot` | `str` | 文保浸泡槽位号（如 `TANK-01-S03`） |
| `desalt_hours` | `float` | 脱盐后进入浸泡时间点（小时），裁剪窗口默认 `[24.0, 720.0)` |
| `max_moisture_pct` | `float \| None` | 最大含水率（%），合法区间 `[40.0, 750.0]` |
| `basic_density_g_cm3` | `float \| None` | 基本密度（g/cm³），合法区间 `[0.06, 1.15]` |
| `peg_molecular_weight` | `float \| None` | PEG 平均分子量（Da），常见 `400 / 1500 / 4000` |
| `bath_temp_c` | `float \| None` | 浴液温度（°C），安全区间 `[15.0, 75.0]` |
| `bath_conc_pct` | `float \| None` | 浴液浓度（%），安全区间 `[2.0, 70.0]` |
| `soak_duration_h` | `float \| None` | 预计浸泡周期（小时） |
| `chloride_ppm` | `float \| None` | 残留氯离子浓度（ppm），上限 `1200.0` |
| `volume_dm3` | `float` | 样件体积（dm³），`<= 0` 视为无效空槽 |
| `thickness_mm` | `float` | 舱木截面厚度（mm），`>= 180.0` 触发龙骨厚材识别 |
| `is_keel_hardwood` | `bool` | 是否古船龙骨硬木珍贵样件 |
| `is_padding` | `bool` | 是否微批补齐占位记录（不参与统计、梯度与排名） |
| `target_retention` | `float` | 实验观测尺寸稳定率标签（范围 `[0.0, 1.0]`） |
| `rule_epoch` | `str` | 绑定的加固规则代次标识（如 `peg-v2.1`） |

### 1.2 数值与等价不变量

1. **空槽零污染**：向任意批次插入任意数量的 `is_padding=True` 或空编号占位项后，归一化统计量、有效样本计数、累积梯度、更新后权重与排序清单必须完全一致。
2. **五态执行等价**：同一有效样件集合分别以单条逐一提交、固定微批切分、整批一次提交、随机乱序排列、多槽分片独立归约后再合并五种方式执行，最终累积梯度、更新后权重及重排结果最大残差不超过 `1e-11`，且方案排序完全一致。
3. **极端数值稳健性**：特征输入含缺失哨兵（`-999.0`、`-9999.0`、`NaN`、`Inf`、`None`）、极大/极小尺度（`1e120`、`1e-120`）或零方差列时，标准化输出保持有限浮点数；大偏移量（`1e9 + delta`）二阶矩归约无有效位抵消失真。
4. **规则代次隔离**：不同 `rule_epoch` 的批次不得混入同一梯度累加器；切换至新代次时自动清零未落盘旧累加器并记录换代计数。
5. **同分稳定排序**：候选方案得分差在 `1e-12` 以内时，按 `(plan_code ASC, specimen_id ASC, tank_slot ASC)` 确定性打破平局。

## 2. SQLite WAL 持久化契约 (`hull_archive`)

- 开启 `PRAGMA journal_mode=WAL`、`PRAGMA busy_timeout=5000` 与 `PRAGMA foreign_keys=ON`。
- **批次幂等**：相同 `batch_id` 且载荷摘要相同直接返回既有回执，不重复步进权重；相同 `batch_id` 但摘要不同抛出冲突错误（HTTP 409）。
- **乐观锁**：权重检查点以 `revision` 递增版本控制，陈旧修订号更新抛出乐观锁冲突异常。
- **同槽多批留档（只追加账本）**：`shard_ledger` 以 `batch_id` 为唯一键、`seq_id` 单调递增，同一浸泡槽 `shard_id` 的每次成功送评都追加一行完整 `records_json` 与 `pre_weights_json`，绝不以后批覆盖前批；`GET /wreck/archive` 的 `shards[].archived_batch_count` 与 `batch_ledger` 可逐批核对。旧版 `UNIQUE(shard_id)` 表结构在打开库时自动迁移为只追加账本并保留全部历史行与顺序。
- **迟到槽位撤回**：按 `shard_id` 在同一事务内把该槽全部批次标记为 `retracted`，并取得按 `seq_id ASC` 排列的剩余有效批次日志与当前检查点修订号；恢复时从规则代次基线出发，对有效批次**按原始提交顺序逐批**执行与送评完全相同的接入/归一化/闸门/定点梯度/步进流程，单次流式解码每批载荷，输出权重与从未摄入该槽（且保留同槽其余批次先后顺序）时逐批重算严格等价。撤回写入遇到跨实例乐观锁竞争时重新快照并重放，不丢失并发提交的有效批次。
- **并发线性化**：`WreckPegPipeline` 以可重入操作锁串行化“批次提交”与“撤回恢复”两个临界区；撤回期间其他槽的送评请求仍可正常完成（在锁上排队），撤回生效后最终检查点必须等于最终有效批次按原顺序重算的结果。
- **失效榜单拒绝重试**：撤回生效后，以相同 `batch_id` 重试属于被撤回槽的批次时，`lookup_batch_receipt`/`process_batch` 抛出 `ShardRetractedError`（`BatchConflictError` 子类，HTTP 409，错误码 `shard_retracted`），不得返回冻结的旧 `response_json` 榜单；向已撤回槽提交新批次同样被拒绝，其他槽不受影响。需要当前视角榜单时可显式传 `on_retracted="recompute"`（HTTP 请求体同名字段），系统按恢复后的检查点对存档记录重新排名，但不重复步进、不重新留档。
- **恢复成本上限**：多槽恢复（时间与 `tracemalloc` 峰值内存）不得超过等价有序回放基线的 1.2 倍；恢复路径复用单遍有序重放并逐批流式释放载荷。

## 3. HTTP JSON API 契约

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /healthz` | 返回服务存活状态与当前档案统计摘要 |
| `GET /routes` | 返回所有可用 API 路由定义 |
| `POST /wreck/peg/rank` | 提交舱木与 PEG 候选方案批次，返回精排清单、更新后权重、批次幂等回执与残差对账结果 |
| `GET /wreck/archive` | 查询规则代次、最新检查点修订号、已归档批次与有效/撤回槽位状态 |
| `POST /wreck/shards/retract` | 按 `shard_id` 撤回故障或污染浸泡槽并回滚重算排序权重 |
| `POST /wreck/rules` | 注册或切换加固规则代次配置 |

## 4. 二期契约演进预留

- `TimberPlanRecord` 预留阶段序列标识与遗址编号扩展位，便于后续接入多阶段 PEG 阶梯升温曲线与跨馆联邦档案同步。
- `hull_archive` 检查点快照结构已采用 JSON 序列化权重与元数据扩展槽，可在不破坏既有 SQLite 表结构的前提下兼容后续新增特征维度与在线探头漂移基线。
