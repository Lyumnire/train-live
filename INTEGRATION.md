# train-live Integration Contract

**Version 1.0.** This document is the formal contract between the panel and the training side — an agent, another developer, any training script. There is one guiding principle and a handful of verifiable interfaces. When the version number changes, older integrations keep working.

Paths below assume the panel lives in a `dashboard/` subdirectory of the training project. If it lives elsewhere, substitute the actual directory.

**English** | [简体中文](INTEGRATION.zh-CN.md)

---

## 0. The guiding principle (read this first)

> **The training process is unaware of the panel.** The training side's only obligation is to **start training through the panel's wrapper**. No callbacks to inject, no HTTP to report, no log format to adapt to. The panel parses stdout on a best-effort basis — if parsing fails it silently degrades to epoch-level display and **never affects training itself**.

```
python dashboard/run_monitored.py --name <run name> -- <your training command and its arguments>
```

- `<run name>` must match the ultralytics run directory of this training (ultralytics writes to `{project}/{name}`, with `project` defaulting to `<project root>/runs`).
- Run it from the training project's root (relative paths inside the training command resolve against the current directory).
- The wrapper tees stdout/stderr to `dashboard/logs/<run name>.log`, maintains a heartbeat file and forwards the exit code. It is **the only integration boundary** — everything inside the wrapper (framework version, log style, tqdm skin) is the panel's problem.

## 1. Data channel contract (the panel receives; the training side only writes what it writes anyway)

| # | Channel | Produced by | Format | Used by the panel for | When missing |
|---|---|---|---|---|---|
| 1 | `runs/<run>/args.yaml` | ultralytics (written at start) | ultralytics standard | run discovery, config display | the run is not recognised |
| 2 | `runs/<run>/results.csv` | ultralytics (appended every epoch) | ultralytics standard (header `epoch,time,...`) | **epoch-level metrics (source of truth)** | no epoch-level data |
| 3 | `dashboard/logs/<run>.log` | stdout tee'd by the wrapper | **free format** (grammar in §4) | live batch loss / it-s / in-epoch progress | falls back to estimated progress; epoch-level unaffected |
| 4 | `dashboard/logs/<run>.live.json` | wrapper (every 5 s) | `{"alive": bool, "t": epoch seconds, "pid": int}` | liveness | inferred from csv freshness |

Older ultralytics versions number the `epoch` column from 0, newer ones from 1. The panel normalises it to *epochs completed* from the first data row, so both behave identically.

## 2. Run life-cycle contract

- **Discovery.** The panel scans `config.run_roots` (default `runs/`, resolved relative to `project_root`) up to depth 3 for `args.yaml`; the directory name is the run name. Discovery, completion and evaluation results are posted to the event feed.
- **Other frameworks.** A directory that has an MMEngine-style `log.txt` (one JSON object per line containing `epoch`) and no `args.yaml` is recognised as a run too; its metric curves come from that log (verified with DEIM / RT-DETR style output). Such runs are not evaluated — their own training scripts do that.
- **State machine.** `pending (no csv) → running (fresh activity) → completed (epochs_done ≥ epochs) → offline (unfinished and csv silent for longer than stale_after_min = 30 min)`
- **Automatic evaluation** (optional; off unless `config.auto_eval` is `true`). About ten minutes after completion (`eval_grace_min`, leaving time for the final plots) the panel runs the image-level P/R/F1 evaluation and writes `runs/<run>/benchmark.json` and `threshold_sweep.csv`.
  - `config.auto_eval=false`: evaluation is off entirely.
  - `config.auto_eval_skip`: runs whose name contains any of these substrings are skipped (e.g. intermediate stages that are not comparable to the target distribution).
  - A manual trigger (the *retry* link on the overview page, or `POST /api/eval`) is subject to neither of the above.
  - A run without `weights/best.pt` is recorded as `skipped`. If `benchmark.json` already exists (after a panel reinstall, say), it is adopted as is.
- **Yielding the GPU.** While a training is running, a small validation set (≤ `eval_max_images_during_training` images) is evaluated on CPU straight away and a large one is deferred to the next gap. Inference proceeds in chunks of 200 images and yields as soon as a training appears. A GPU failure falls back to CPU once.

## 3. HTTP API contract (panel port 8501)

Read-only endpoints (stay readable while streaming publicly):

| Endpoint | Description |
|---|---|
| `GET /api/config` | Panel summary (port, whether automatic evaluation is on, repository URL) |
| `GET /api/runs` | Every run with its summary (status / progress / best metrics / evaluation summary) |
| `GET /api/status?run=` | Live status of one run (progress, ETA, latest epoch, GPU, evaluation state) |
| `GET /api/series?run=&tags=a,b,c` | Epoch-level time series (tags below) |
| `GET /api/batch?run=&seconds=` | Batch-level points (parsed from stdout) |
| `GET /api/gpu?seconds=` | GPU samples (utilization / memory / temperature / power, aggregated to 10 s) |
| `GET /api/benchmark?run=` | Evaluation result + threshold-sweep curve data |
| `GET /api/notices` / `GET /api/meta?run=` | Event feed / training config and environment |

Write endpoints (require an `X-Write-Token` header equal to `write_token` in `config.json`; no check when the token is empty):

| Endpoint | Body | Purpose |
|---|---|---|
| `POST /api/notices` | `{"run": "<run name or null>", "level": "info\|good\|bad", "text": "..."}` | **Post a notice before/after training** (step 3 of the agent protocol) |
| `POST /api/eval` | `{"run": "..."}` | Trigger evaluation manually (also for skipped / disabled runs) |
| `DELETE /api/run?run=` | — | Remove from the archive and ignore for good (files on disk are untouched) |

Metric tag names (`/api/series`): `train/{box,cls,dfl}_loss`, `val/{box,cls,dfl}_loss`, `metrics/{precision,recall,mAP50,mAP50-95}(B)`, `lr/pg0`, `epoch/time_s`, `gpu/{util,mem_used,temp,power}`.

## 4. Batch-level log grammar (best effort · extend, never break)

In `<run>.log` the panel recognises **training progress lines** of the shape below (match the line head, then extract the rate loosely):

```
line head (required, whitespace separated):
  {epoch}/{epochs} [{mem}G] {box_loss} {cls_loss} {dfl_loss} {instances} {imgsz}: {pct}%
tail form A (ultralytics default tqdm):
  ... {it}/{n} [{elapsed}<{remaining}, {rate}it/s]
tail form B (a tqdm variant in some environments):
  ... {it}/{n} {rate}it/s {elapsed}<{remaining}
```

- Forms A and B are supported. **When a form C shows up, the panel extends its parser; the training side never changes.**
- Lines that fail to parse are ignored. If the whole batch-level channel fails, the panel shows *epoch level + estimated progress*; curves, archive and evaluation are unaffected.
- Heartbeat file schema: `{"alive": true, "t": <unix seconds>, "pid": <int>}`; on exit the wrapper writes `{"alive": false, ..., "exit": <code>}`.

## 5. Evaluator interface contract (replaceable)

Automatic evaluation has two steps. The panel does the **inference**: it loads `weights/best.pt` and, for every validation image, takes the highest confidence among detections of the positive classes as that image's score. The evaluator does the **scoring**, and the scoring can be replaced:

| Item | Contract |
|---|---|
| Positive image | the image's label file contains any class listed in `config.positive_classes` |
| Intermediates written by the panel | `gt.json`: `{image name: 0\|1}`; `predictions.json`: `{image name: score}` (under `data/eval/<run>/`) |
| The evaluator must implement | `load_ground_truth(path) -> dict`, `load_predictions(path) -> dict`, `evaluate_dataset(gt, pred, thresh_min, thresh_max, thresh_step) -> (best, records)` |
| Return value | `records`: one entry per threshold with `threshold/precision/recall/f1/tp/fp/fn/tn` (written verbatim to `threshold_sweep.csv`); `best`: that same data for the best threshold as a **separate object** (the panel adds fields to it), from which the panel writes `benchmark.json` |
| Selecting it | `config.evaluator` = `null` → built-in `evaluators/image_f1.py`; a module path (absolute, or relative to `project_root`) → your own evaluator |

Built-in rule: score ≥ θ counts as positive; θ\* is the threshold with the highest F1 (the smallest θ on ties). `evaluators/image_f1.py` doubles as the reference implementation for custom evaluators.

## 6. Red lines (the panel's promises to the training side)

1. The panel treats `runs/` as **read-only** (sole exception: the evaluation outputs `benchmark.json` and `threshold_sweep.csv` written into the run directory).
2. Nothing enters the training process: no injected callbacks, no imports, no signals.
3. Training is unaffected whether the panel crashes, is not running, or is deleted. A self-healing launcher exists (`start_panel.bat`, restarts 5 s after a crash).
4. Evaluations of large validation sets are always deferred while a training is running; small ones use CPU only. Evaluation never competes with training for the GPU.

## 7. Agent checklist (before every training)

1. Is the panel running? `curl http://127.0.0.1:8501/api/config` (otherwise `python dashboard/server.py`)
2. Start through the wrapper: `python dashboard/run_monitored.py --name <run name> -- <your training command>`
3. Post a notice before training: `POST /api/notices`
4. Do nothing when training ends (evaluation, if enabled, plus archiving are automatic). Do not start the next training while an evaluation is running.

The step-by-step procedure for agents is in [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md).
