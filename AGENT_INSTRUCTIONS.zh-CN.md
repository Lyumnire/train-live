# train-live 面板 · Agent 训练接线协议

> 本文件是给执行训练的 Agent（任何能跑命令的编程助手）的**强制协议**。每次启动任何训练之前，必须按顺序执行以下步骤。训练代码零改动——面板只被动接收训练进程本来就在产生的数据。
>
> 下文路径按"面板放在训练项目的 `dashboard/` 子目录"来写；放在别处时替换为实际目录。

[English](AGENT_INSTRUCTIONS.md) | **简体中文**

## 1. 启动面板（幂等，已在运行则跳过）

```bash
# 先检查是否已在运行（返回 JSON = 已运行，跳到第 2 步）
curl -s -m 3 http://127.0.0.1:8501/api/config
# 未运行则后台启动：
python dashboard/server.py
```

## 2. 用包装器启动训练（必须，不要绕过包装器直接启动训练）

```bash
python dashboard/run_monitored.py --name <实验名> -- <原训练命令及参数>
```

- `--name` 必须与本次实验的 run 目录名完全一致（ultralytics 的 `name`），面板靠它把日志对应到 run 目录
- 在训练项目根目录下执行（训练命令里的相对路径按当前目录解析）
- 包装器只做三件事：把训练的 stdout/stderr 实时 tee 到 `dashboard/logs/<实验名>.log`、写心跳文件、原样转发退出码
- 训练进程完全无感知；即使面板崩溃，包装器仍正常写日志、训练照跑

示例：

```bash
python dashboard/run_monitored.py --name yolo11n_exp1 -- yolo train model=yolo11n.pt data=mydata.yaml epochs=50
```

## 3. 训练前发一条公告（推荐）

写操作需要令牌（面板的写保护）。先从 `dashboard/config.json` 读 `write_token`：

```bash
TOKEN=$(python -c "import json;print(json.load(open('dashboard/config.json',encoding='utf-8'))['write_token'])")
curl -X POST http://127.0.0.1:8501/api/notices -H "Content-Type: application/json" -H "X-Write-Token: $TOKEN" -d "{\"run\":\"<实验名>\",\"level\":\"info\",\"text\":\"<本次训练目的/改动说明>\"}"
```

不带令牌的写操作会返回 403（这是有意设计：局域网/公网观众只读）。

## 4. 训练结束后（面板全自动，无需干预）

- 自动评测若已开启（`auto_eval`），训练退出约 10 分钟后面板会执行：加载 `weights/best.pt` 在验证集上推理，交给评测器（内置的图像级 P/R/F1 阈值扫描，或 `config.json` 里 `evaluator` 指定的自定义模块），产出 `runs/<run>/benchmark.json` 和 `threshold_sweep.csv`
- 图像级 P / R / F1、θ*、阈值扫描曲线自动出现在总览页并存入存档
- **评测进行中（GPU 空闲窗口）不要启动新训练**，等总览页 F1 卡出现数字（一般几分钟）
- 评测失败时事件流会提示，可在总览页点"重试"（在页面上手动操作时，浏览器会要求输入一次 `write_token`）

## 红线

1. 不要杀 `python dashboard/server.py`（面板进程）
2. 不要并行启动第二个训练（只有一块 GPU 时；面板评测也会排队等待）
3. `runs/` 目录对面板只读（唯一例外：评测产物 `benchmark.json`、`threshold_sweep.csv`）；训练脚本不要往面板目录写任何东西
4. 任何训练命令（自定义脚本、其他框架）都同样用包装器包一层，`--name` 取该次实验的 run 目录名

> **数据契约与 API 的正式定义见 [INTEGRATION.zh-CN.md](INTEGRATION.zh-CN.md)（版本 1.0）**：接入只需 run_monitored 包装器，日志格式无需适配；接口变更按版本号向后兼容。
