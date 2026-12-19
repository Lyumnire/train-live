# train-live · Agent wiring protocol

> This file is the **mandatory protocol** for any agent that runs training (any coding assistant that can execute commands). Follow the steps below, in order, before starting any training. Training code does not change — the panel only receives data the training process produces anyway.
>
> Paths below assume the panel lives in a `dashboard/` subdirectory of the training project. If it lives elsewhere, substitute the actual directory.

**English** | [简体中文](AGENT_INSTRUCTIONS.zh-CN.md)

## 1. Start the panel (idempotent; skip if already running)

```bash
# Check first (a JSON reply means it is running — go to step 2)
curl -s -m 3 http://127.0.0.1:8501/api/config
# Otherwise start it in the background:
python dashboard/server.py
```

## 2. Start training through the wrapper (mandatory; never launch training around the wrapper)

```bash
python dashboard/run_monitored.py --name <run name> -- <your training command and its arguments>
```

- `--name` must be exactly the run directory name of this experiment (ultralytics' `name`); the panel uses it to match the log to the run directory.
- Run it from the training project's root (relative paths inside the training command resolve against the current directory).
- The wrapper does three things only: tees the training's stdout/stderr to `dashboard/logs/<run name>.log` in real time, writes a heartbeat file, and forwards the exit code unchanged.
- The training process is completely unaware of it. Even if the panel crashes, the wrapper keeps writing its log and training carries on.

Example:

```bash
python dashboard/run_monitored.py --name yolo11n_exp1 -- yolo train model=yolo11n.pt data=mydata.yaml epochs=50
```

## 3. Post a notice before training (recommended)

Writes need a token (the panel's write protection). Read `write_token` from `dashboard/config.json` first:

```bash
TOKEN=$(python -c "import json;print(json.load(open('dashboard/config.json',encoding='utf-8'))['write_token'])")
curl -X POST http://127.0.0.1:8501/api/notices -H "Content-Type: application/json" -H "X-Write-Token: $TOKEN" -d "{\"run\":\"<run name>\",\"level\":\"info\",\"text\":\"<what this training is for / what changed>\"}"
```

Writes without the token get a 403 (by design: LAN and public viewers are read-only).

## 4. After training ends (fully automatic; no action needed)

- If automatic evaluation is enabled, about ten minutes after the training process exits the panel evaluates: it loads `weights/best.pt`, runs it on the validation set and hands the scores to the evaluator (the built-in image-level P/R/F1 threshold sweep, or the custom module named by `evaluator` in `config.json`), producing `runs/<run>/benchmark.json` and `threshold_sweep.csv`.
- Image-level P / R / F1, θ\* and the threshold-sweep curve appear on the overview page and go into the archive.
- **Do not start the next training while an evaluation is running** (it uses the idle GPU window). Wait for the F1 card on the overview page to show a number — usually a few minutes.
- If evaluation fails, the event feed says so and the *retry* link on the overview page re-queues it (when a human does this in the browser, it asks for the `write_token` once).

## Red lines

1. Do not kill `python dashboard/server.py` (the panel process).
2. Do not start a second training in parallel (when there is a single GPU; panel evaluations queue as well).
3. The `runs/` directory is read-only to the panel (sole exception: the evaluation outputs `benchmark.json` and `threshold_sweep.csv`), and training scripts must not write into the panel directory.
4. Wrap **any** training command (custom scripts, other frameworks) the same way, with `--name` set to that experiment's run directory name.

> **The data-channel and API contract is defined in [INTEGRATION.md](INTEGRATION.md) (version 1.0):** integrating takes nothing but the run_monitored wrapper, no log format needs adapting, and interface changes stay backwards compatible by version number.
