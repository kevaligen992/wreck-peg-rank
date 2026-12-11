> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# wreck_peg_rank — 水下沉船饱水舱木聚乙二醇加固择优微批梯度累积与重排等价

面向水下沉船饱水舱木样件与聚乙二醇（PEG）加固候选方案批次的纯 Python 3.11 标准库工程，输出分子链渗透加固方案择优权重与确定性重排等价清单。

## 快速验证与命令行探测

无需安装任何第三方依赖，可在本机直接运行全量单元测试与命令行验证：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

如果本地环境装有 `pytest`，同样可直接运行：

```bash
PYTHONPATH=src pytest -q
```

使用内置命令行运行端到端演示、吞吐与内存基准以及故障槽位回滚演练：

```bash
PYTHONPATH=src python3 -m wreck_peg_rank demo
PYTHONPATH=src python3 -m wreck_peg_rank bench --specimens 600 --batch-size 24
PYTHONPATH=src python3 -m wreck_peg_rank fault-replay
```

启动本机 HTTP JSON 服务（默认监听 `127.0.0.1:18557`，持久化至临时或指定 SQLite 文件）：

```bash
PYTHONPATH=src python3 -m wreck_peg_rank serve --host 127.0.0.1 --port 18557 --db ./hull_archive.sqlite3
```

## 核心架构与子包职责

源码位于 `src/wreck_peg_rank/`，由 7 个物理隔离的领域子包与顶层编排层构成：

- `timber_intake`：舱木样件与 PEG 候选方案批次接入、脱盐后时间窗边界裁剪、空槽/填充位掩码过滤及规范键微批切分。
- `polymer_norm`：版本化特征缩放、缺失哨兵隔离、极端尺度（`1e120` / `1e-120`）稳健压缩与零方差保护。
- `decay_gate`：严重腐朽坍塌或传感器漂移样件降权隔离、物理安全界限裁决及超厚古船龙骨硬木长尾样件保护。
- `bath_combiner`：多文保槽分片规范排序、`10^15` 定点整数累加与锚点平移二阶矩归约，确保单条/微批/合批/乱序/分片五态等价。
- `soak_ranker`：规则代次锁定的加固方案精排打分、正则化排序梯度微批累积、换代自动清零隔离与范数限幅步进。
- `hull_archive`：SQLite WAL 持久化文保档案，支持规则代次管理、批次幂等去重、权重检查点乐观锁、同槽多批只追加留档，以及迟到槽位原子撤回、按有效批次原序重算恢复与失效批次重试拒绝。
- `conserve_audit`：批前/批后排序一致性与评分残差对账、五态等价对拍验证器及 O(N) 吞吐/P95/内存基准。

详细设计与数据契约请参阅 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP JSON 接口一览

服务启动后暴露以下领域端点：

- `GET /healthz`：服务健康检查与当前档案摘要
- `GET /routes`：列出所有已注册接口路由
- `POST /wreck/peg/rank`：提交舱木与 PEG 方案批次并返回精排清单与归档回执
- `GET /wreck/archive`：查看规则代次、检查点修订号与槽位账本
- `POST /wreck/shards/retract`：撤回指定异常浸泡槽并原子回滚重算权重
- `POST /wreck/rules`：注册或查询加固规则代次配置

## 可选容器运行方式

如需在隔离容器中运行本服务，可使用项目根目录的最小化单容器编排文件（宿主机端口映射 `18557 -> 8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18557/healthz
```
