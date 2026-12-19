# train-live

**被动读取训练日志的本地训练监看面板** —— epoch 曲线、批次级实时流、GPU 状态、可选的训练后自动评测、历史 run 存档对比。训练代码零改动。

[English](README.md) | **简体中文**

![总览（暗色）](docs/overview-dark.png)

## 它解决什么问题

在终端里训练，看到的是一屏滚动的进度条；TensorBoard 给的是事后的曲线。train-live 是一块可以挂在副屏上、或者通过局域网分享给队友的实时监看屏——训练进程照常运行，什么都不用改。

**哪些是通用的，哪些不是。** *监看*与任务无关：面板不解释你的类别和指标，ultralytics 往 `results.csv` 里写什么（或 MMEngine 风格的训练日志里有什么），它就画什么；批次级进度来自训练的 stdout；GPU 状态来自 `nvidia-smi`。*评测*是唯一与任务相关的一环，而且**可选，默认关闭**。内置评测器只回答一个问题——*这张图里有没有第 X 类？*——给出图像级 Precision / Recall / F1 和置信度阈值扫描。如果你要的不是这个指标，换成自己的评测器模块，或者干脆不开。其余边界见[已知限制](#已知限制)。

## 特性

- **训练进程零感知**：面板不往训练里注入任何代码，不发回调、不改日志格式。面板挂了，训练也不会受影响。
- **epoch 级 + 批次级**：每个 epoch 的 loss / mAP / lr 来自训练本来就在写的 `results.csv`；批次级实时 loss、it/s、epoch 内进度来自训练的 stdout。
- **GPU 状态**：利用率、显存、温度、功耗，1 Hz 采样，只靠 `nvidia-smi` 查询，不需要装任何 GPU 库。
- **可选的自动评测**：训练完成后加载 `best.pt` 在验证集上推理，给出图像级 Precision / Recall / F1 与最优置信度阈值 θ\*，并画出阈值扫描曲线。
- **历史存档对比**：`runs/` 下的所有 run 自动发现并导入；多 run 曲线叠加、F1 对比。
- **Agent 接线协议**：给编程助手（Claude Code、Codex CLI 等）的一份强制协议，让它每次训练都自动接到面板上（见 [AGENT_INSTRUCTIONS.zh-CN.md](AGENT_INSTRUCTIONS.zh-CN.md)）。
- **局域网 / 公网可看**：手机、平板、队友都能看；写操作有令牌保护，观众只读。
- **零前端构建**：原生 JS + 本地 ECharts，没有 CDN 依赖；后端只依赖 FastAPI + uvicorn + PyYAML。

## 30 秒预览（不需要训练）

```bash
git clone https://github.com/Lyumnire/train-live.git
cd train-live
pip install -r requirements.txt
python demo/make_demo.py                        # 伪造 3 个 run：已完成 / 训练中 / 已中断
python server.py --config demo/config.demo.json
```

打开 <http://127.0.0.1:8502>。演示数据完全合成，数据库和日志隔离在 `demo/` 下，随时可以整个目录删掉。

## 快速开始

### 1. 安装到你的训练项目里

```bash
cd <你的训练项目根目录>           # 训练命令在这里执行，runs/ 默认也落在这里
git clone https://github.com/Lyumnire/train-live.git dashboard
pip install -r dashboard/requirements.txt
```

> 要用自动评测，环境里还得有 `ultralytics`（`pip install ultralytics`）。用 YOLO 训练的话你本来就有。

### 2. 启动面板

```bash
python dashboard/server.py
```

首次启动会自动生成 `dashboard/config.json`，其中含一个随机的写令牌。浏览器打开 <http://127.0.0.1:8501>。

Windows 下可以双击 `dashboard/start_panel.bat`：面板崩溃 5 秒后自动重启，日志写在 `dashboard/data/server.log`。

### 3. 用包装器启动训练（唯一要改的事）

```bash
python dashboard/run_monitored.py --name <实验名> -- <原训练命令>

# 例如
python dashboard/run_monitored.py --name yolo11n_exp1 -- yolo train model=yolo11n.pt data=mydata.yaml epochs=50
```

- `<实验名>` 必须与训练的 run 目录名一致（ultralytics 的 `name`）。
- 包装器只是把训练的 stdout 实时 tee 到 `dashboard/logs/<实验名>.log`、写个心跳文件、原样转发退出码——训练进程根本感觉不到它。
- 用别的方式启动的训练也能看：面板会扫描 `runs/` 并导入历史 run，只是少了批次级实时数据。

### 4. 让局域网里的人也能看

把 `dashboard/config.json` 里的 `"host"` 改成 `"0.0.0.0"`，重启面板，同一网络下的手机 / 平板打开 `http://<本机IP>:8501`。

> 如果你的训练项目本身是 git 仓库，建议把 `dashboard/` 加进 `.gitignore`，或者改用 `git submodule` 引入。

## 页面一览

| 总览（亮色） · 已完成的 run 带评测结果 |
|---|
| ![总览（亮色）](docs/overview-light.png) |

| 指标 · 多 run 曲线叠加 | 存档 · 历史记录与对比 |
|---|---|
| ![指标](docs/metrics.png) | ![存档](docs/archive.png) |

- **总览**：run 状态（epoch 进度、ETA、双层进度条）、10 项关键指标、GPU 四曲线、12 张训练曲线小图（点击放大）、评测卡与阈值扫描、事件流。
- **指标**：全指标树 + 大图 + EMA 平滑 + 对数轴 + 跨 run 叠加。
- **存档**：所有 run 的表格（状态 / 模型 / 数据集 / 轮数 / Best mAP / F1@θ\* / 时长），勾选即对比。
- **关于**：该 run 的训练配置（`args.yaml` 分组展示）与环境信息。

## 工作原理

面板对所有数据源都是**被动接收**：

| 层级 | 数据 | 来源 |
|---|---|---|
| epoch 级 | loss / mAP / lr | tail `runs/<run>/results.csv` |
| 批次级 | 实时 loss、it/s、epoch 内进度 | tail `dashboard/logs/<run>.log`（包装器 tee 出来的 stdout） |
| 系统级 | GPU 利用率 / 显存 / 温度 / 功耗 | `nvidia-smi` 查询 |
| 评测级 | 图像级 P / R / F1 + θ\* | 训练完成后 `best.pt` 推理验证集 + 评测器模块 |

对 `runs/` 目录只读。唯一例外：评测会把 `benchmark.json` 和 `threshold_sweep.csv` 写回 run 目录。

**支持的框架**

- **ultralytics（YOLO 系列）**：读 `args.yaml` 与 `results.csv`。detect、segment、pose、OBB 的 loss、mAP、P/R 都能画；新旧两种 epoch 编号方式都兼容。分类训练能被跟踪（进度、lr、耗时），但它的 loss / accuracy 列目前不画——见已知限制。
- **MMEngine 风格日志**（DEIM、RT-DETR 等）：目录下有逐行 JSON 的 `log.txt` 即可识别为 run，指标取自训练日志。这类 run 不做评测，由各自的训练脚本自行评测。

## 自动评测（可选，默认关闭）

把 `"auto_eval"` 设为 `true` 开启。训练完成约 10 分钟后（留出收尾绘图的时间），面板会：

1. 从 run 的 `args.yaml` 找到数据集配置，读取验证集图像列表；
2. 构建图像级真值：标签文件里出现 `positive_classes`（默认 `[0]`）中任一类的图像记为正样本；
3. 加载 `weights/best.pt` 逐图推理，取**目标类检测框的最大置信度**作为该图的图像得分；
4. 把得分交给评测器：对 `[0.01, 0.95]` 内每个阈值 θ 统计 TP / FP / FN / TN → P / R / F1，θ\* = F1 最高的阈值；
5. 把结果写入 `runs/<run>/benchmark.json` 与 `threshold_sweep.csv`，显示在总览页并进入存档。

**不会跟训练抢 GPU**：有训练在跑时，小验证集（≤ 600 张）直接走 CPU 立即评测，大验证集自动延后到训练间隙；评测分块推理，中途发现新训练启动立即让卡；显存不足或 GPU 出错自动降级 CPU。

**用自己的评分逻辑**：写一个模块，实现 `load_ground_truth` / `load_predictions` / `evaluate_dataset` 三个函数（签名与返回值见 [INTEGRATION.zh-CN.md §5](INTEGRATION.zh-CN.md)），然后把它的路径填进 `config.json` 的 `evaluator`。[`evaluators/image_f1.py`](evaluators/image_f1.py) 是内置实现，可以直接当参考。

## 配置项

`config.json` 在首次启动时由 [`config.example.json`](config.example.json) 生成：

| 键 | 默认 | 说明 |
|---|---|---|
| `host` | `127.0.0.1` | 改成 `0.0.0.0` 即局域网可访问 |
| `port` | `8501` | |
| `project_root` | `..` | `run_roots` 中相对路径的解析基准（相对面板目录，或绝对路径）。默认即训练项目根目录 |
| `run_roots` | `["runs"]` | 扫描哪些目录来发现 run（深度 ≤ 3） |
| `auto_eval` | `false` | 训练完成后是否自动评测；无论开关如何，都可手动触发 |
| `evaluator` | `null` | `null` = 内置评测器；或自定义评测器模块的路径 |
| `positive_classes` | `[0]` | 哪些类别 id 让一张图算作正样本 |
| `auto_eval_skip` | `[]` | 名称包含这些子串的 run 不自动评测（例如与目标分布不可比的中间阶段） |
| `eval_thresh` | `0.01` ~ `0.95`，步长 `0.01` | θ 扫描范围 |
| `eval_max_images` | `20000` | 评测最多使用的验证图像数，超出则均匀抽样 |
| `eval_max_images_during_training` | `600` | 训练进行中时，不超过这个数的验证集直接用 CPU 评测；更大的延后 |
| `eval_min_free_vram_mb` | `4000` | 用 GPU 评测所需的最小空闲显存，不足则走 CPU |
| `eval_grace_min` | `10` | 训练完成后等待多少分钟再评测 |
| `stale_after_min` | `30` | 日志停滞多少分钟判定为"中断 / 停滞" |
| `write_token` | 首次启动随机生成 | 写操作（发公告 / 触发评测 / 删除存档）所需的令牌；留空 = 不设防 |
| `repo_url` | 本仓库地址 | 关于页显示的开源地址 |
| `logs_dir` / `data_dir` | `logs` / `data` | 包装器日志目录（保持 `logs`，包装器固定写到这里）/ SQLite 数据库目录 |

多个项目可以共用一份代码：`python dashboard/server.py --config <另一份配置的路径>`。

## 给 Agent 的接线协议

让编程助手替你跑训练时，把 [AGENT_INSTRUCTIONS.zh-CN.md](AGENT_INSTRUCTIONS.zh-CN.md) 交给它（或放进项目的 `AGENTS.md` 里引用）。协议只有四步：

1. 面板在运行吗？不在就 `python dashboard/server.py`。
2. 用包装器启动训练：`python dashboard/run_monitored.py --name <实验名> -- <原训练命令>`。
3. 训练前发一条公告到事件流。
4. 训练结束后什么都不用做；评测期间不要启动下一个训练。

数据通道、run 状态机、HTTP API、日志行文法的正式定义见 [INTEGRATION.zh-CN.md](INTEGRATION.zh-CN.md)。

## 公网直播与写保护

面板本身只是个 HTTP 服务，任何内网穿透工具都能把它暴露到公网（以 ngrok 为例：`ngrok http 8501`）。暴露之前请知悉：

- **写操作受令牌保护**：发公告、触发评测、删除存档都必须携带 `X-Write-Token` 请求头，值为 `config.json` 的 `write_token`。令牌为空等于不设防——**要暴露到公网，请务必保持它非空**。
- 面板会显示 run 名称、数据集路径、完整训练配置等信息，公开前自行确认没有不想让人看到的内容。
- 经隧道转发的请求在面板看来来自本机，所以写保护只认令牌、不认来源地址。

## 已知限制

- 批次级实时数据只对经 `run_monitored.py` 启动的 run 生效，且只识别 ultralytics 风格的进度行；历史 run 和其他框架的 run 只有 epoch 级。
- **指标集是按检测任务设计的。** 分类训练能被跟踪，但 loss / accuracy 曲线不显示。其他框架只有写出 MMEngine 风格的 `log.txt` 才会被识别。
- 内置评测器只针对 ultralytics 的检测权重和"图像里有没有某类"这个问题。其他任务形态需要自定义评测器。
- GPU 曲线从面板启动的时刻开始记录；只读取第一块 GPU，且只支持 NVIDIA（`nvidia-smi`）。
- 只在 Windows + Python 3.10 上实测过。Linux 和 macOS 理论可用，但未验证。
- 界面目前只有中文。

## 致谢

- 界面与交互设计受小米 [MiMo RL 训练直播页](https://mimo.xiaomi.com/rl) 启发，代码从零实现。
- 图表使用 [Apache ECharts](https://echarts.apache.org/) 5.5.1（Apache-2.0）；`web/echarts.min.js` 是其未经修改的发行文件。

## License

[MIT](LICENSE)
