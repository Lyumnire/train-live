# train-live 接入规范（Integration Contract）

**版本 1.0**。本文件是面板与训练端（Agent / 其他开发者 / 任何训练脚本）之间的正式契约。规则只有一条核心原则和若干可查证的接口；版本号变更时向后兼容（旧接入方无需改动即可继续工作）。

下文路径按"面板放在训练项目的 `dashboard/` 子目录"来写；放在别处时，把 `dashboard/` 换成实际目录即可。

[English](INTEGRATION.md) | **简体中文**

---

## 0. 核心原则（先读这个）

> **训练进程零感知。** 训练端唯一的义务是：**用面板的包装器启动训练**。不需要注入回调、不需要上报 HTTP、不需要适配任何日志格式。面板对 stdout 只做"尽力而为"的解析——解析失败会静默降级为 epoch 级显示，**永不影响训练本身**。

```
python dashboard/run_monitored.py --name <实验名> -- <原训练命令及其参数>
```

- `<实验名>` 必须与本次训练的 ultralytics run 目录名一致（ultralytics 按 `{project}/{name}` 落盘，默认 project=项目根/runs）
- 在训练项目根目录下执行（训练命令里的相对路径按当前目录解析）
- 包装器职责：tee stdout/stderr 到 `dashboard/logs/<实验名>.log`、维护心跳文件、原样转发退出码。它是**唯一的接入边界**——包装器之内的一切（框架版本、日志风格、tqdm 皮肤）面板自己消化

## 1. 数据通道契约（面板主动接收，训练端只管写自己本来就在写的东西）

| # | 通道 | 产生者 | 格式 | 面板用途 | 缺失时 |
|---|---|---|---|---|---|
| 1 | `runs/<run>/args.yaml` | ultralytics（训练开始即写） | ultralytics 标准 | run 发现、配置展示 | run 不会被识别 |
| 2 | `runs/<run>/results.csv` | ultralytics（每 epoch 追加） | ultralytics 标准（表头 `epoch,time,...`） | **epoch 级指标（权威数据源）** | 无 epoch 级数据 |
| 3 | `dashboard/logs/<run>.log` | 包装器 tee 的 stdout | **自由格式**（见 §4 行文法） | 批次级实时 loss / it-s / epoch 内进度 | 降级为估算进度，epoch 级不受影响 |
| 4 | `dashboard/logs/<run>.live.json` | 包装器（每 5s） | `{"alive": bool, "t": epoch秒, "pid": int}` | 存活判断 | 用 csv 新鲜度推断 |

`results.csv` 的 epoch 列在旧版 ultralytics 里从 0 起编号、新版从 1 起编号，面板按首个数据行自动归一为"已完成轮数"，两者行为一致。

## 2. run 生命周期契约

- **发现**：面板扫描 `config.run_roots`（默认 `runs/`，相对 `project_root` 解析）下深度 ≤3 的 `args.yaml`，目录名即 run 名；发现/完成/评测结果都会写入事件流
- **非 ultralytics 框架**：目录下有 MMEngine 风格的 `log.txt`（每行一个 JSON、含 `epoch` 字段）且没有 `args.yaml` 时，也会被识别为 run，指标曲线取自其训练日志（在 DEIM / RT-DETR 系列上验证过）。这类 run 不做自动评测，由各自的训练脚本自行评测
- **状态机**：`pending（无csv）→ running（有新鲜活动）→ completed（epochs_done ≥ epochs）→ offline（未完成且 csv 停滞超 stale_after_min=30min）`
- **自动评测**（可选；`config.auto_eval` 为 `true` 时才启用，默认关闭）：completed 后约 10 分钟（`eval_grace_min`，留出收尾绘图）自动执行图像级 P/R/F1 评测，产物写回 `runs/<run>/benchmark.json` 与 `threshold_sweep.csv`
  - `config.auto_eval=false`：整体关闭
  - `config.auto_eval_skip`：名称包含这些子串的 run 跳过（例如与目标分布不可比的中间阶段）
  - 手动触发（总览页"重试"或 `POST /api/eval`）不受以上两项限制
  - run 目录下没有 `weights/best.pt` 时记为 `skipped`；若已有 `benchmark.json`（例如面板重装后），直接收编
- **评测让卡**：训练运行时，小验证集（≤ `eval_max_images_during_training` 张）走 CPU 立即评测，大验证集自动延后到训练间隙；评测分块推理（200 张/块），块间发现训练启动立即让卡。评测失败 GPU 自动降级 CPU 重试一次

## 3. HTTP API 契约（面板端口 8501）

只读端点（公开直播时保持可读）：

| 端点 | 说明 |
|---|---|
| `GET /api/config` | 面板摘要（端口、是否开启自动评测、仓库地址） |
| `GET /api/runs` | 全部 run 及汇总（状态/进度/最佳指标/评测摘要） |
| `GET /api/status?run=` | 单 run 实时状态（进度、ETA、最新epoch、GPU、评测状态） |
| `GET /api/series?run=&tags=a,b,c` | epoch 级时序（tag 见下表） |
| `GET /api/batch?run=&seconds=` | 批次级点（来自 stdout 解析） |
| `GET /api/gpu?seconds=` | GPU 采样（利用率/显存/温度/功耗，10s 聚合） |
| `GET /api/benchmark?run=` | 评测结果 + 阈值扫描曲线数据 |
| `GET /api/notices` / `GET /api/meta?run=` | 事件流 / 训练配置与环境 |

写端点（需 `X-Write-Token` 头，值为 `config.json` 的 `write_token`；令牌为空时不校验）：

| 端点 | 体 | 用途 |
|---|---|---|
| `POST /api/notices` | `{"run": "<实验名或null>", "level": "info\|good\|bad", "text": "..."}` | **训练前后发公告**（Agent 接线协议第 3 步） |
| `POST /api/eval` | `{"run": "..."}` | 手动触发评测（被 skip / 关闭的 run 也走这里） |
| `DELETE /api/run?run=` | — | 从存档移除并永久忽略（不动磁盘文件） |

指标 tag 命名（/api/series）：`train/{box,cls,dfl}_loss`、`val/{box,cls,dfl}_loss`、`metrics/{precision,recall,mAP50,mAP50-95}(B)`、`lr/pg0`、`epoch/time_s`、`gpu/{util,mem_used,temp,power}`。

## 4. 批次级日志行文法（尽力解析 · 只扩展不破坏）

面板在 `<run>.log` 中识别形如下面的**训练进度行**（先匹配行头，再宽松提取速率）：

```
行头（必需，空白分隔）:
  {epoch}/{epochs} [{mem}G] {box_loss} {cls_loss} {dfl_loss} {instances} {imgsz}: {pct}%
尾部形态 A（ultralytics 默认 tqdm）:
  ... {it}/{n} [{elapsed}<{remaining}, {rate}it/s]
尾部形态 B（部分环境的 tqdm 变体）:
  ... {it}/{n} {rate}it/s {elapsed}<{remaining}
```

- 已知形态 A、B 均支持；**未来出现形态 C 时，面板负责扩展解析，训练端无需任何改动**
- 解析失败的行被忽略；整个批次级通道失败时面板显示"epoch 级 + 估算进度"，核心功能（曲线/存档/评测）完全不受影响
- 心跳文件 schema：`{"alive": true, "t": <unix秒>, "pid": <int>}`，训练退出时写 `{"alive": false, ..., "exit": <code>}`

## 5. 评测器接口契约（可替换）

自动评测分两步：面板负责**推理**（加载 `weights/best.pt`，在验证集上逐图取"目标类检测框的最大置信度"作为图像得分），评测器负责**打分**。打分逻辑可以替换：

| 项 | 约定 |
|---|---|
| 正样本定义 | 验证集图像对应的标签文件中出现 `config.positive_classes` 中的任一类 |
| 面板写出的中间件 | `gt.json`：`{图像文件名: 0\|1}`；`predictions.json`：`{图像文件名: 得分}`（位于 `data/eval/<run>/`） |
| 评测器需实现 | `load_ground_truth(path) -> dict`、`load_predictions(path) -> dict`、`evaluate_dataset(gt, pred, thresh_min, thresh_max, thresh_step) -> (best, records)` |
| 返回值 | `records`：逐阈值记录列表，每条含 `threshold/precision/recall/f1/tp/fp/fn/tn`（原样写入 `threshold_sweep.csv`）；`best`：最优阈值那一条的**独立对象**（面板会往里附加字段），面板从中读取同名指标写入 `benchmark.json` |
| 指定方式 | `config.evaluator` 为 `null` = 内置 `evaluators/image_f1.py`；填模块路径（绝对路径，或相对 `project_root`）= 自定义评测器 |

内置评测器的判定规则：得分 ≥ θ 判为正；θ* = F1 最高的阈值（并列时取最小的 θ）。`evaluators/image_f1.py` 可直接当作自定义评测器的参考实现。

## 6. 红线（面板对训练端的承诺）

1. 面板对 `runs/` **只读**（唯一例外：评测产物 `benchmark.json`、`threshold_sweep.csv` 写入 run 目录）
2. 无任何代码进入训练进程：无回调注入、无 import、无信号
3. 面板崩溃 / 未启动 / 被删，训练都不受影响；面板有自愈启动器（`start_panel.bat`，崩溃 5s 重启）
4. 有训练 running 时大验证集评测一律延后，小验证集只用 CPU；评测永不与训练抢 GPU

## 7. Agent 检查单（每次训练前）

1. 面板在运行？`curl http://127.0.0.1:8501/api/config`（否则 `python dashboard/server.py`）
2. 用包装器启动：`python dashboard/run_monitored.py --name <实验名> -- <原训练命令>`
3. 训练前发公告：`POST /api/notices`
4. 训练完成后什么都不用做（评测若已开启则自动执行，并自动入档）；评测期间不要启动下一个训练

给 Agent 的完整操作步骤见 [AGENT_INSTRUCTIONS.zh-CN.md](AGENT_INSTRUCTIONS.zh-CN.md)。
