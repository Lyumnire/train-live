# train-live

**A zero-intrusion local dashboard for watching model training runs** — epoch curves, a batch-level live stream, GPU status, an optional post-training evaluation, and an archive that compares every run. Your training code does not change at all.

**English** | [简体中文](README.zh-CN.md)

![Overview (dark theme)](docs/overview-dark.png)

*The UI is currently Chinese-only; screenshots are shown as-is.*

## What it is for

Training in a terminal gives you a wall of progress bars; TensorBoard gives you curves after the fact. train-live is a live view you can keep open on a second screen — or share with your team over the LAN — while the training process carries on exactly as before.

**What is generic, and what is not.** *Monitoring* is task-agnostic: the panel never interprets your classes or metrics. It plots whatever ultralytics writes to `results.csv` (or whatever an MMEngine-style training log contains), tails the training's stdout for batch-level progress, and samples the GPU with `nvidia-smi`. *Evaluation* is the one task-specific piece, and it is optional — off by default. The built-in evaluator answers a single question, *does this image contain class X?*, with image-level precision / recall / F1 and a confidence-threshold sweep. If that is not your metric, plug in your own evaluator module or leave evaluation off. The remaining limits are listed under [Known limitations](#known-limitations).

## Features

- **Zero footprint in the training process.** No code is injected into training: no callbacks, no HTTP reporting, no log-format requirements. If the panel crashes, training does not notice.
- **Epoch-level and batch-level.** Per-epoch loss / mAP / lr come from the `results.csv` ultralytics already writes; live batch loss, it/s and in-epoch progress come from the training's stdout.
- **GPU status.** Utilization, memory, temperature and power at 1 Hz, from plain `nvidia-smi` queries — no GPU libraries to install.
- **Optional automatic evaluation.** After training, load `best.pt`, run it on the validation set and report image-level Precision / Recall / F1 with the best confidence threshold θ\*, plus the full threshold-sweep curve.
- **Archive and comparison.** Every run under `runs/` is discovered and imported automatically; overlay curves and compare F1 across runs.
- **An Agent wiring protocol.** A short, mandatory protocol for coding assistants (Claude Code, Codex CLI, …) that gets every training they launch wired into the panel automatically — see [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md).
- **LAN / public viewing.** Phone, tablet or teammates can watch; write operations are token-protected, so viewers are read-only.
- **No frontend build step.** Vanilla JS with a vendored ECharts and no CDN. The backend needs only FastAPI, uvicorn and PyYAML.

## 30-second preview (no training required)

```bash
git clone https://github.com/Lyumnire/train-live.git
cd train-live
pip install -r requirements.txt
python demo/make_demo.py                        # fabricates 3 runs: finished / in progress / interrupted
python server.py --config demo/config.demo.json
```

Open <http://127.0.0.1:8502>. The demo data is entirely synthetic and lives under `demo/`, isolated from your own config and database — delete the folder whenever you like.

## Quick start

### 1. Install into your training project

```bash
cd <your training project>                     # where you run training and where runs/ lives
git clone https://github.com/Lyumnire/train-live.git dashboard
pip install -r dashboard/requirements.txt
```

> Automatic evaluation additionally needs `ultralytics` in the environment (`pip install ultralytics`). If you train with YOLO you already have it.

### 2. Start the panel

```bash
python dashboard/server.py
```

The first start generates `dashboard/config.json` with a random write token. Open <http://127.0.0.1:8501>.

On Windows you can double-click `dashboard/start_panel.bat` instead: it restarts the panel 5 s after a crash and logs to `dashboard/data/server.log`.

### 3. Start training through the wrapper (the only thing you change)

```bash
python dashboard/run_monitored.py --name <run name> -- <your training command>

# e.g.
python dashboard/run_monitored.py --name yolo11n_exp1 -- yolo train model=yolo11n.pt data=mydata.yaml epochs=50
```

- `<run name>` must match the training run's directory name (ultralytics' `name`).
- The wrapper only tees the training's stdout to `dashboard/logs/<run name>.log`, writes a heartbeat file and forwards the exit code — the training process cannot tell it is there.
- Training started any other way still shows up: the panel scans `runs/` and imports historical runs. You just miss the batch-level live data.

### 4. Let others on the LAN watch

Set `"host"` to `"0.0.0.0"` in `dashboard/config.json`, restart the panel, and open `http://<your IP>:8501` from a phone or tablet on the same network.

> If your training project is itself a git repository, add `dashboard/` to its `.gitignore`, or import it as a `git submodule`.

## Tour

| Overview, light theme — a finished run with its evaluation |
|---|
| ![Overview (light theme)](docs/overview-light.png) |

| Metrics — overlaying runs | Archive — history and comparison |
|---|---|
| ![Metrics](docs/metrics.png) | ![Archive](docs/archive.png) |

- **Overview**: run status (epoch progress, ETA, two-level progress bar), ten headline numbers, four GPU curves, twelve small training curves (click to enlarge), the evaluation card with its threshold sweep, and the event feed.
- **Metrics**: the full metric tree with a large chart, EMA smoothing, log axis and cross-run overlay.
- **Archive**: a table of every run (status / model / dataset / epochs / best mAP / F1@θ\* / duration). Tick runs to compare them.
- **About**: the run's training configuration (`args.yaml`, grouped) and environment.

## How it works

The panel is **passive** towards every data source:

| Level | Data | Source |
|---|---|---|
| epoch | loss / mAP / lr | tail of `runs/<run>/results.csv` |
| batch | live loss, it/s, in-epoch progress | tail of `dashboard/logs/<run>.log` (stdout tee'd by the wrapper) |
| system | GPU utilization / memory / temperature / power | `nvidia-smi` queries |
| evaluation | image-level P / R / F1 + θ\* | after training: `best.pt` on the validation set + an evaluator module |

The `runs/` directory is read-only to the panel. The sole exception: evaluation writes `benchmark.json` and `threshold_sweep.csv` back into the run directory.

**Supported frameworks**

- **ultralytics (YOLO family).** Reads `args.yaml` and `results.csv`. Losses, mAP and precision / recall are plotted for detect, segment, pose and OBB. Both the old and the new epoch-numbering convention are handled. Classification runs are tracked (progress, lr, timing) but their loss / accuracy columns are not plotted yet — see limitations.
- **MMEngine-style logs** (DEIM, RT-DETR, …). A directory containing a line-delimited JSON `log.txt` is recognised as a run, and its metrics are read from the log. Such runs are not evaluated; their own training scripts do that.

## Automatic evaluation (optional, off by default)

Enable it with `"auto_eval": true`. About ten minutes after a run finishes (leaving time for the final plots) the panel:

1. finds the dataset config from the run's `args.yaml` and reads the validation image list;
2. builds image-level ground truth: an image is positive if its label file contains any class in `positive_classes` (default `[0]`);
3. loads `weights/best.pt` and runs it on every image — the image's score is the **highest confidence among detections of the positive classes**;
4. hands the scores to the evaluator: for every threshold θ in `[0.01, 0.95]` it counts TP / FP / FN / TN and derives P / R / F1; θ\* is the threshold with the highest F1;
5. writes `runs/<run>/benchmark.json` and `threshold_sweep.csv`, shows the result on the overview and files it in the archive.

**It never competes with training for the GPU.** While a training is running, a small validation set (≤ 600 images) is evaluated on CPU straight away and a large one is deferred to the next gap. Inference proceeds in chunks and yields as soon as a new training appears. Low VRAM or a GPU error falls back to CPU.

**Bring your own scoring.** Write a module that exposes `load_ground_truth`, `load_predictions` and `evaluate_dataset` (signatures and return values in [INTEGRATION.md §5](INTEGRATION.md)), then point `evaluator` in `config.json` at it. [`evaluators/image_f1.py`](evaluators/image_f1.py) is the built-in implementation and doubles as the reference.

## Configuration

`config.json` is generated on first start from [`config.example.json`](config.example.json):

| Key | Default | Meaning |
|---|---|---|
| `host` | `127.0.0.1` | Set to `0.0.0.0` to make the panel reachable on the LAN |
| `port` | `8501` | |
| `project_root` | `..` | Base for relative paths in `run_roots` (relative to the panel directory, or absolute). The default is the training project's root |
| `run_roots` | `["runs"]` | Directories scanned for runs (depth ≤ 3) |
| `auto_eval` | `false` | Evaluate automatically after training. Manual triggering works either way |
| `evaluator` | `null` | `null` = built-in evaluator; otherwise the path of your own evaluator module |
| `positive_classes` | `[0]` | Class ids that make an image count as positive |
| `auto_eval_skip` | `[]` | Runs whose name contains any of these substrings are not evaluated automatically (e.g. intermediate stages that are not comparable to the target distribution) |
| `eval_thresh` | `0.01` to `0.95`, step `0.01` | Range of the θ sweep |
| `eval_max_images` | `20000` | Maximum number of validation images; larger sets are sampled evenly |
| `eval_max_images_during_training` | `600` | While training is running, validation sets no larger than this are evaluated on CPU immediately; larger ones are deferred |
| `eval_min_free_vram_mb` | `4000` | Minimum free VRAM to evaluate on the GPU; otherwise CPU is used |
| `eval_grace_min` | `10` | Minutes to wait after training finishes before evaluating |
| `stale_after_min` | `30` | Minutes of log silence before a run counts as *interrupted / stalled* |
| `write_token` | random, generated on first start | Token required for write operations (post a notice, trigger evaluation, delete from the archive). Empty = unprotected |
| `repo_url` | this repository | The project URL shown on the About page |
| `logs_dir` / `data_dir` | `logs` / `data` | Wrapper log directory (keep `logs` — the wrapper always writes there) / SQLite database directory |

One copy of the code can serve several projects: `python dashboard/server.py --config <path to another config>`.

## Wiring up an AI agent

When a coding assistant runs training for you, hand it [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md) (or reference it from your project's `AGENTS.md`). The protocol has four steps:

1. Is the panel running? If not, `python dashboard/server.py`.
2. Start training through the wrapper: `python dashboard/run_monitored.py --name <run name> -- <your training command>`.
3. Post a notice to the event feed before training.
4. Do nothing when training ends. Do not start the next training while an evaluation is running.

The data channels, run state machine, HTTP API and log grammar are specified in [INTEGRATION.md](INTEGRATION.md).

## Public streaming and write protection

The panel is a plain HTTP service, so any tunnel can put it on the internet (with ngrok, for instance: `ngrok http 8501`). Before you do:

- **Write operations are token-protected.** Posting notices, triggering evaluations and deleting archive entries all require an `X-Write-Token` header whose value is the `write_token` in `config.json`. An empty token means no protection — **keep it non-empty if the panel is reachable from the internet**.
- The panel displays run names, dataset paths and the full training configuration. Check there is nothing in there you would rather not show.
- Requests forwarded by a tunnel look local to the panel, so the protection relies on the token, never on the caller's address.

## Known limitations

- Batch-level live data exists only for runs started through `run_monitored.py`, and only for ultralytics-style progress lines. Historical runs and other frameworks are epoch-level.
- **The metric set is detection-oriented.** Classification runs are tracked, but their loss / accuracy curves are not shown. Other frameworks only appear at all if they write an MMEngine-style `log.txt`.
- The built-in evaluator targets ultralytics detection weights and the image-level presence question. Other task shapes need a custom evaluator.
- GPU curves start when the panel starts. Only the first GPU is read, and only from NVIDIA (`nvidia-smi`).
- Tested on Windows with Python 3.10. Linux and macOS should work but have not been verified.
- The UI is Chinese-only.

## Acknowledgements

- The interface and interaction design are inspired by Xiaomi's [MiMo RL training live page](https://mimo.xiaomi.com/rl). The code is written from scratch.
- Charts are drawn with [Apache ECharts](https://echarts.apache.org/) 5.5.1 (Apache-2.0); `web/echarts.min.js` is its unmodified distribution file.

## License

[MIT](LICENSE)
