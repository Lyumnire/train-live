#!/usr/bin/env python3
"""train-live 数据采集层。设计原则：训练进程零感知，一切接收都是被动的——
  · epoch 级：tail runs/<run>/results.csv（ultralytics 本来就在写）
  · 批次级：tail logs/<run>.log（run_monitored.py 包装器 tee 出来）
  · GPU：nvidia-smi 查询（不装任何依赖，不碰 GPU 计算）
  · 自动评测：事件触发（训练完成后），加载 best.pt 推理 val 集，再交给评测器
    （内置 evaluators/image_f1.py；或 config.evaluator 指定的自定义模块）
所有线程的任何异常都不允许外溢；对训练目录只读（评测产物另写入 run 目录）。"""

import csv
import json
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import yaml

from store import Store

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# ultralytics 进度行行头（tqdm 条形样式在不同环境下有两种尾部：
#   旧: "45%|██▌ | 45/110 [00:16<00:19, 2.80it/s]"
#   新: "35% ███ 39/110 2.5it/s 17.8s<28.8s"
# 行头统一为 "epoch/total memG box cls dfl instances imgsz: pct%"，尾部只宽松搜 it/s）
PROG_RE = re.compile(
    r"^\s*(\d+)/(\d+)\s+(?:([\d.]+)G)?\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s+\d+:\s*"
    r"(\d+)%")
IT_RE = re.compile(r"([\d.]+)\s*it/s")


class TailFile:
    """增量读取一个可能正在被追加的文本文件，返回完整的新行（\r \n 均视为换行）。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.offset = 0
        self.buf = ""

    def poll(self):
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.offset:  # 文件被截断/重建
            self.offset, self.buf = 0, ""
        if size == self.offset and not self.buf:
            return []
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self.offset)
                chunk = f.read()
                self.offset = f.tell()
        except OSError:
            return []
        self.buf += chunk
        norm = self.buf.replace("\r\n", "\n").replace("\r", "\n")
        parts = norm.split("\n")
        self.buf = parts[-1]
        return parts[:-1]


def parse_args_yaml(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            a = yaml.safe_load(f)
        return {
            "epochs": int(a.get("epochs") or 0) or None,
            "model": a.get("model"),
            "data": a.get("data"),
            "save_dir": a.get("save_dir"),
        }
    except Exception:
        return {}


def parse_meta_json(run_dir: Path):
    p = run_dir / "experiment_meta.json"
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            m = json.load(f)
        return {"stage": m.get("stage"), "initial_checkpoint": m.get("initial_checkpoint"),
                "meta": m}
    except Exception:
        return {}


CSV_COLS = {
    "epoch": "epoch", "time": "time_s",
    "train/box_loss": "box", "train/cls_loss": "cls", "train/dfl_loss": "dfl",
    "metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map5095",
    "val/box_loss": "val_box", "val/cls_loss": "val_cls", "val/dfl_loss": "val_dfl",
    "lr/pg0": "lr",
}


def parse_csv_line(header, line):
    vals = [v.strip() for v in line.split(",")]
    if len(vals) != len(header):
        return None
    row = {}
    for name, v in zip(header, vals):
        key = CSV_COLS.get(name)
        if not key:
            continue
        try:
            row[key] = float(v) if v not in ("", "null") else None
        except ValueError:
            row[key] = None
    if row.get("epoch") is None:
        return None
    row["epoch"] = int(row["epoch"])
    return row


class GpuPoller:
    """nvidia-smi 查询，1Hz。内存里留最近 1 小时 1Hz 原始点，库里存 10s 聚合。"""

    def __init__(self, cfg, store):
        self.cfg, self.store = cfg, store
        self.ring = deque(maxlen=3600)
        self.latest = None
        self.ok = True

    def _query(self):
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
               "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        f = lambda s: float(s.replace("N/A", "0") or 0)
        util, mem_used, mem_total, temp, power = (f(x) for x in parts[:5])
        if not (0 <= util <= 100 and 0 < mem_total < 102400 and mem_used <= mem_total):
            raise ValueError(f"nvidia-smi 异常采样: {parts}")  # 丢弃本轮坏样本
        return {"util": util, "mem_used": mem_used, "mem_total": mem_total,
                "temp": temp, "power": power}

    def loop(self):
        last_db = 0.0
        acc = []
        while True:
            try:
                s = self._query()
                s["t"] = time.time()
                self.ok = True
                self.ring.append(s)
                self.latest = s
                acc.append(s)
                if s["t"] - last_db >= self.cfg["gpu_db_resolution_s"]:
                    n = len(acc) or 1
                    self.store.add_gpu(
                        s["t"], round(sum(x["util"] for x in acc) / n, 1),
                        max(x["mem_used"] for x in acc), s["mem_total"],
                        max(x["temp"] for x in acc), max(x["power"] for x in acc))
                    acc, last_db = [], s["t"]
            except Exception:
                self.ok = False
            time.sleep(self.cfg["gpu_interval_s"])

    def has_free_vram(self, min_mb):
        return self.latest is None or (self.latest["mem_total"] - self.latest["mem_used"]) >= min_mb


class EvalWorker:
    """训练完成后的自动评测：predict val 集 → 生成预测 JSON → 交给评测器（内置或自定义）。"""

    def __init__(self, cfg, store, gpu_poller, project_root: Path, dashboard_dir: Path):
        self.cfg, self.store, self.gpu = cfg, store, gpu_poller
        self.root = project_root
        self.dir = dashboard_dir
        self.queue = deque()
        self.lock = threading.Lock()
        self.evaluating = None

    def enqueue(self, run):
        with self.lock:
            if run not in self.queue and self.evaluating != run:
                self.queue.append(run)
                self.store.set_benchmark(run, status="pending", detail="等待评测")

    def _val_images(self, data_yaml: Path):
        spec = yaml.safe_load(open(data_yaml, "r", encoding="utf-8"))
        base = Path(spec["path"]) if spec.get("path") else data_yaml.parent
        if not base.is_absolute():
            # 相对 path：优先按数据集 yaml 所在目录解析（path: . 即"与 yaml 同目录"），
            # 解析不到再退回当前工作目录
            near = (data_yaml.parent / base).resolve()
            base = near if near.exists() else base
        val = Path(spec["val"]) if Path(spec["val"]).is_absolute() else base / spec["val"]
        imgs = []
        if val.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG"):
                imgs.extend(list(val.glob(ext)))
        elif val.is_file():
            for line in open(val, "r", encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                p = Path(line)
                imgs.append(p if p.is_absolute() else base / p)
        return imgs, spec.get("names", {})

    def _load_scorer(self):
        """加载评测器。config.evaluator 为空 → 内置 image_f1；否则按路径加载自定义模块。
        自定义模块需提供 load_ground_truth / load_predictions / evaluate_dataset 三个函数。"""
        spec = self.cfg.get("evaluator")
        if not spec:
            # 内置评测器随代码走：按本文件自身位置定位，与数据目录/启动方式无关
            path = Path(__file__).resolve().parent / "evaluators" / "image_f1.py"
        else:
            path = Path(spec)
            if not path.is_absolute():
                path = self.root / path
        if not path.exists():
            raise FileNotFoundError(f"评测器模块不存在：{path}")
        import importlib.util
        name = "trainlive_evaluator_" + re.sub(r"\W", "_", path.stem)
        mod_spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[name] = mod  # 先注册再执行：模块内的 dataclass 等需要能在 sys.modules 里找到自己
        mod_spec.loader.exec_module(mod)
        return mod

    def _build_gt(self, imgs, positive_classes):
        gt = {}
        for p in imgs:
            lb = p.with_suffix(".txt")
            lb = Path(str(lb).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\"))
            pos = 0
            try:
                for line in open(lb, "r", encoding="utf-8"):
                    parts = line.split()
                    if parts and int(float(parts[0])) in positive_classes:
                        pos = 1
                        break
            except OSError:
                pass
            gt[p.name] = pos
        return gt

    def _run_job(self, run):
        if self.store.is_ignored(run):
            return
        info = self.store.run(run)
        rdir = Path(info["dir"])
        out = rdir / "benchmark.json"
        best = rdir / "weights" / "best.pt"
        if not best.exists():
            # 没有 best.pt（非 ultralytics 框架的 run，或权重未保存）→ 跳过而非报错
            self.store.set_benchmark(run, status="skipped",
                                     detail="run 目录下没有 weights/best.pt，跳过自动评测")
            return
        if out.exists():  # 之前已评过（如面板重装后库是空的），直接收编
            try:
                rep = json.load(open(out, "r", encoding="utf-8"))
                self.store.set_benchmark(
                    run, status="done", theta=rep.get("threshold"), precision=rep.get("precision"),
                    recall=rep.get("recall"), f1=rep.get("f1"), tp=rep.get("tp"), fp=rep.get("fp"),
                    fn=rep.get("fn"), tn=rep.get("tn"),
                    report_json=json.dumps(rep, ensure_ascii=False), created_at=time.time(),
                    detail="已存在的评测结果")
                return
            except Exception:
                pass
        self.store.set_benchmark(run, status="running", detail="正在推理验证集…", created_at=time.time())
        data_yaml = Path(info["data"]) if info["data"] and Path(info["data"]).exists() else None
        if data_yaml is None:
            self.store.set_benchmark(run, status="failed", detail="找不到数据集配置")
            return
        imgs, names = self._val_images(data_yaml)
        if len(imgs) > self.cfg["eval_max_images"]:
            step = len(imgs) // self.cfg["eval_max_images"] + 1
            imgs = imgs[::step]
        # 评测饥饿修复：训练运行时，小验证集用 CPU 立即评测（fold 类仅几百张、分钟级）；
        # 大验证集（会抢大量 CPU/GPU）仍延后到训练间隙。
        during_training = self._training_active()
        if during_training and len(imgs) > self.cfg.get("eval_max_images_during_training", 600):
            self.store.set_benchmark(run, status="pending", detail="训练进行中且验证集较大，评测延后")
            return
        # 图像级 GT：标签文件里出现 positive_classes 中任一类的图像记为正样本
        positive = set(self.cfg.get("positive_classes", [0]))
        gt = self._build_gt(imgs, positive)
        work = self.dir / "data" / "eval" / run
        work.mkdir(parents=True, exist_ok=True)
        gt_path = work / "gt.json"
        pred_path = work / "predictions.json"
        json.dump(gt, open(gt_path, "w", encoding="utf-8"))
        from ultralytics import YOLO
        device = "cpu" if during_training else (0 if self.gpu.has_free_vram(self.cfg["eval_min_free_vram_mb"]) else "cpu")
        model = YOLO(str(best))
        pred = {}
        CHUNK = 200  # 分块推理：每块前检查训练是否出现，出现则立即让卡（红线保护）

        def infer(imgs_list, dev):
            """返回 False = 检测到训练启动，要求延后。"""
            for i in range(0, len(imgs_list), CHUNK):
                if dev == 0 and self._training_active():
                    return False
                for r in model.predict(source=[str(p) for p in imgs_list[i:i + CHUNK]], conf=0.0,
                                       imgsz=640, device=dev, stream=True, verbose=False):
                    conf = r.boxes.conf if r.boxes is not None else None
                    if conf is None or len(conf) == 0:
                        pred[Path(r.path).name] = 0.0
                        continue
                    # 图像级得分 = 属于 positive_classes 的检测框的最大置信度（其它类别不计）
                    scores = conf.cpu().numpy()
                    cls = r.boxes.cls.cpu().numpy()
                    hit = scores[[int(c) in positive for c in cls]]
                    pred[Path(r.path).name] = float(hit.max()) if len(hit) else 0.0
            return True

        try:
            ok = infer(imgs, device)
        except Exception as e:
            if device == 0 and ("cuda" in str(e).lower() or "out of memory" in str(e).lower()):
                self.store.set_benchmark(run, status="running", detail="GPU 推理失败，自动降级 CPU 重试…")
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                pred = {}
                ok = infer(imgs, "cpu")
                device = "cpu"   # 记录实际使用的设备
            else:
                raise
        if ok is False:
            self.store.set_benchmark(run, status="pending", detail="检测到新训练，评测让出GPU并延后")
            self.store.add_notice(run, "info", "新训练已启动，评测自动让出 GPU，训练结束后继续")
            return
        json.dump(pred, open(pred_path, "w", encoding="utf-8"))
        # 评测器以库方式调用（内置或自定义模块，接口见 evaluators/image_f1.py），产物文件由面板自己写
        scorer = self._load_scorer()
        gt_dict = scorer.load_ground_truth(gt_path)
        pred_dict = scorer.load_predictions(pred_path)
        best, records = scorer.evaluate_dataset(
            gt_dict, pred_dict,
            thresh_min=self.cfg["eval_thresh"]["min"],
            thresh_max=self.cfg["eval_thresh"]["max"],
            thresh_step=self.cfg["eval_thresh"]["step"])
        rep = {k: best.get(k) for k in ("threshold", "precision", "recall", "f1",
                                        "tp", "fp", "fn", "tn",
                                        "total_images", "positive_images", "negative_images")}
        json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        with open(rdir / "threshold_sweep.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["threshold", "precision", "recall", "f1",
                                              "tp", "fp", "fn", "tn"], extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
        self.store.set_benchmark(
            run, status="done", theta=rep.get("threshold"), precision=rep.get("precision"),
            recall=rep.get("recall"), f1=rep.get("f1"), tp=rep.get("tp"), fp=rep.get("fp"),
            fn=rep.get("fn"), tn=rep.get("tn"), report_json=json.dumps(rep, ensure_ascii=False),
            created_at=time.time(), detail=f"device={device}, images={len(imgs)}")
        self.store.add_notice(run, "good",
                              f"自动评测完成：F1={rep.get('f1'):.4f} @ θ*={rep.get('threshold')} "
                              f"(P={rep.get('precision'):.4f} R={rep.get('recall'):.4f})")

    def _training_active(self):
        return any(r["status"] == "running" for r in self.store.runs())

    def loop(self):
        while True:
            try:
                with self.lock:
                    run = self.queue.popleft() if self.queue else None
                    if run:
                        self.evaluating = run
                # 训练中的延后决策已移入 _run_job（按验证集大小分流：小集 CPU 立即评，大集延后）
                if run:
                    try:
                        self._run_job(run)
                    except Exception as e:
                        self.store.set_benchmark(run, status="failed", detail=str(e)[-500:])
                        self.store.add_notice(run, "bad", f"自动评测异常：{str(e)[-160:]}")
                    finally:
                        with self.lock:
                            self.evaluating = None
                else:
                    time.sleep(2)
            except Exception:
                time.sleep(5)


class Recorder:
    def __init__(self, cfg: dict, dashboard_dir: Path):
        self.dir = dashboard_dir
        self.cfg = cfg
        # project_root 是 run_roots 中相对路径的解析基准。默认 ".." = 面板目录的上一级：
        # 把面板放在训练项目的 dashboard/ 子目录里时，run_roots "runs" 即 <项目>/runs
        root = Path(cfg.get("project_root") or "..")
        self.root = root if root.is_absolute() else (dashboard_dir / root).resolve()
        self.store = Store(dashboard_dir / self.cfg["data_dir"] / "trainlive.db")
        self.gpu = GpuPoller(self.cfg, self.store)
        self.eval = EvalWorker(self.cfg, self.store, self.gpu, self.root, dashboard_dir)
        self._csv_tails = {}     # run -> (TailFile, header, last_epoch)
        self._log_tails = {}     # log path -> (TailFile, run_name, last_store_t)
        self._heartbeats = {}    # run -> ts of wrapper heartbeat
        self._mm_tails = {}      # mmengine(非 ultralytics) run -> TailFile(log.txt)
        # 面板重启 = 评测全部中断：孤儿 running 重置为 pending，watchdog 会重新排队
        self.store._exec("UPDATE benchmarks SET status='pending' WHERE status='running'")
        self._stop = threading.Event()

    # -------------------------------------------------------- discovery
    def _scan_roots(self):
        found = {}
        for root in self.cfg["run_roots"]:
            rp = Path(root) if Path(root).is_absolute() else self.root / root
            if not rp.exists():
                continue
            for args_y in rp.glob("**/args.yaml"):
                rel = args_y.parent
                depth = len(rel.relative_to(rp).parts)
                if depth > 3:
                    continue
                d = rel
                if d.is_dir():
                    found[d.name] = {"dir": d, "root": str(rp)}
        return found

    def _scan_mmengine_roots(self):
        """非 ultralytics 框架（DEIM/MMEngine 风格）的 run：目录含 log.txt（JSON 行）且无 args.yaml。"""
        found = {}
        for root in self.cfg["run_roots"]:
            rp = Path(root) if Path(root).is_absolute() else self.root / root
            if not rp.exists():
                continue
            for pat in ("*/log.txt", "*/*/log.txt"):
                for logf in rp.glob(pat):
                    d = logf.parent
                    if not d.is_dir() or (d / "args.yaml").exists():
                        continue
                    found[d.name] = {"dir": d, "root": str(rp), "log": logf}
        return found

    def _ingest_mmengine_line(self, name, line, t_now=None):
        try:
            d = json.loads(line)
        except Exception:
            return False
        if not isinstance(d, dict) or "epoch" not in d:
            return False
        coco = d.get("test_coco_eval_bbox") or []
        self.store.upsert_epoch(name, {
            "epoch": int(d["epoch"]) + 1,
            "time_s": t_now,  # 该 epoch 完成的 wall-clock 时刻（差值=每轮耗时）
            "box": d.get("train_loss_bbox"),
            "cls": d.get("train_loss_mal"),
            "dfl": d.get("train_loss_giou"),
            "map50": coco[1] if len(coco) > 1 else None,
            "map5095": coco[0] if len(coco) > 0 else None,
            "lr": d.get("train_lr"),
        })
        return True

    def _ingest_mmengine_file(self, name, path):
        try:
            lines = open(path, "r", encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            return
        for ln in lines:
            self._ingest_mmengine_line(name, ln.strip())
        tail = self._mm_tails.get(name)
        if tail:
            try:
                tail.offset = Path(path).stat().st_size
                tail.buf = ""
            except OSError:
                pass

    def discovery_loop(self):
        while not self._stop.is_set():
            try:
                for name, info in self._scan_roots().items():
                    if self.store.is_ignored(name):
                        continue
                    row = self.store.run(name)
                    if row and row["dir"]:
                        continue
                    # row 存在但 dir 为 NULL = 旧竞态残缺行（log_loop 抢先建行）→ 补全
                    d = info["dir"]
                    a = parse_args_yaml(d / "args.yaml")
                    meta = parse_meta_json(d)
                    has_csv = (d / "results.csv").exists()
                    status = "running" if not has_csv else "offline"
                    self.store.upsert_run(
                        name=name, root=info["root"], dir=str(d), status=status,
                        stage=meta.get("stage"), model=a.get("model"), data=a.get("data"),
                        epochs=a.get("epochs"),
                        started_at=(d / "args.yaml").stat().st_mtime,
                        meta_json=json.dumps({"initial_checkpoint": meta.get("initial_checkpoint")},
                                             ensure_ascii=False))
                    if not row:
                        hint = ("评测将在完成后自动执行" if self.cfg.get("auto_eval", True) else "训练进行中") \
                            if not has_csv else "已导入历史记录"
                        self.store.add_notice(name, "info", f"发现训练 run：{name}（{hint}）")
                    self._ingest_whole_csv(name, d / "results.csv")
                # 非 ultralytics（MMEngine/DEIM 等）：注册 + 解析其训练日志为指标曲线
                for name, info in self._scan_mmengine_roots().items():
                    if self.store.is_ignored(name):
                        continue
                    row = self.store.run(name)
                    if row and row["dir"]:
                        if name not in self._mm_tails:
                            self._mm_tails[name] = TailFile(info["log"])
                            self._ingest_mmengine_file(name, info["log"])
                        continue
                    logf = info["log"]
                    try:
                        fresh = time.time() - logf.stat().st_mtime < self.cfg["stale_after_min"] * 60
                        started = logf.stat().st_mtime
                    except OSError:
                        continue
                    self.store.upsert_run(
                        name=name, root=info["root"], dir=str(info["dir"]),
                        status="running" if fresh else "completed",
                        model=info["dir"].name, epochs=None, started_at=started,
                        last_activity=logf.stat().st_mtime)
                    if not row:
                        self.store.add_notice(name, "info",
                                              f"发现训练 run：{name}（非 ultralytics 框架，指标取自其训练日志，不自动评测）")
                    self._mm_tails[name] = TailFile(logf)
                    self._ingest_mmengine_file(name, logf)
            except Exception:
                pass
            self._stop.wait(10)

    # ------------------------------------------------------------- csv
    def _ingest_line(self, name, tail, line):
        """解析一行 results.csv 并入库，返回是否写入。
        epoch 列归一为"已完成轮数"：旧版 ultralytics 从 0 起编号（首行为 0）→ +1，
        这样新旧版本下 done >= planned 的完成判定一致。"""
        if getattr(tail, "header", None) is None:
            return False
        row = parse_csv_line(tail.header, line)
        if not row:
            return False
        if getattr(tail, "epoch_base", None) is None:
            tail.epoch_base = 1 if row["epoch"] == 0 else 0
        row["epoch"] += tail.epoch_base
        self.store.upsert_epoch(name, row)
        return True

    def _parse_csv_stream(self, name, tail, first=False):
        """处理增量行；first=True 时从头灌入（历史导入）。返回是否写入过。"""
        wrote = False
        lines = [tail.buf] if first else tail.poll()
        if first and lines:
            tail.buf = ""
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("epoch,"):
                tail.header = [h.strip() for h in line.split(",")]  # noqa: 属性动态
                tail.epoch_base = None  # noqa
                continue
            if self._ingest_line(name, tail, line):
                wrote = True
        return wrote

    def _ingest_whole_csv(self, name, path):
        if not path.exists():
            return
        tail = TailFile(path)
        tail.header = None
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            return
        wrote = False
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("epoch,"):
                tail.header = [h.strip() for h in line.split(",")]
                tail.epoch_base = None
                continue
            if self._ingest_line(name, tail, line):
                wrote = True
        tail.offset = path.stat().st_size if path.exists() else 0
        tail.buf = ""
        self._csv_tails[name] = tail
        if wrote:
            self._refresh_run_progress(name)

    def _refresh_run_progress(self, name):
        info = self.store.run(name)
        if not info:
            return
        eps = self.store.epochs(name)
        done = eps[-1]["epoch"] if eps else 0
        last_t = Path(info["dir"], "results.csv").stat().st_mtime if Path(info["dir"], "results.csv").exists() else None
        self.store.upsert_run(name=name, epochs_done=done, last_activity=last_t)

    def csv_loop(self):
        while not self._stop.is_set():
            try:
                for name, tail in list(self._csv_tails.items()):
                    if self._parse_csv_stream(name, tail):
                        self._refresh_run_progress(name)
                # 新发现的 run 可能晚于 discovery 挂 tail
                for name, row in ((r["name"], r) for r in self.store.runs()):
                    if name not in self._csv_tails and Path(row["dir"], "results.csv").exists():
                        self._ingest_whole_csv(name, Path(row["dir"], "results.csv"))
            except Exception:
                pass
            self._stop.wait(1.0)

    # ------------------------------------------------------------- log
    def log_loop(self):
        logs = self.dir / self.cfg["logs_dir"]
        logs.mkdir(parents=True, exist_ok=True)
        while not self._stop.is_set():
            try:
                for lp in logs.glob("*.log"):
                    run = lp.stem
                    if lp not in self._log_tails:
                        self._log_tails[lp] = (TailFile(lp), run, 0.0)
                    tail, run, last_store = self._log_tails[lp]
                    now = time.time()
                    self._heartbeats[run] = now  # 包装器进程在写日志即视为活跃
                    for line in tail.poll():
                        clean = ANSI_RE.sub("", line)
                        m = PROG_RE.match(clean)
                        if not m:
                            continue
                        epoch_cur, epoch_tot = int(m.group(1)), int(m.group(2))
                        box, cls, dfl = float(m.group(4)), float(m.group(5)), float(m.group(6))
                        pct = int(m.group(7)) / 100.0
                        m2 = IT_RE.search(clean)
                        it_s = float(m2.group(1)) if m2 else None
                        if now - last_store >= 2.0:
                            self.store.add_batch(run, now, epoch_cur, pct, box, cls, dfl, it_s)
                            last_store = now
                            self.store.touch_run(run, now)
                    self._log_tails[lp] = (tail, run, last_store)
                # 心跳文件兜底（包装器每 5s 更新）
                for hb in logs.glob("*.live.json"):
                    try:
                        data = json.load(open(hb, "r", encoding="utf-8"))
                        if data.get("alive"):
                            self._heartbeats[hb.stem.replace(".live", "")] = data.get("t", time.time())
                    except Exception:
                        pass
            except Exception:
                pass
            self._stop.wait(1.0)

    # -------------------------------------------------------- watchdog
    def watchdog_loop(self):
        stale = self.cfg["stale_after_min"] * 60
        while not self._stop.is_set():
            try:
                for row in self.store.runs():
                    name, status = row["name"], row["status"]
                    eps = self.store.epochs(name)
                    done = eps[-1]["epoch"] if eps else 0
                    planned = row["epochs"]
                    last_act = row["last_activity"] or 0
                    hb = self._heartbeats.get(name, 0)
                    # mmengine（长 epoch 预训练）日志间隔可达 30+ 分钟，停滞阈值放宽 4 倍
                    eff_stale = stale * 4 if planned is None else stale
                    fresh = (time.time() - last_act < eff_stale) or (time.time() - hb < 30)
                    # 误判 completed 的 mmengine run：日志重新刷新 → 翻转回 running
                    if status == "completed" and planned is None and row["dir"] and fresh:
                        try:
                            logp = Path(row["dir"], "log.txt")
                            if logp.exists() and time.time() - logp.stat().st_mtime < eff_stale:
                                self.store.set_run_status(name, "running")
                                status = "running"
                        except OSError:
                            pass
                    if status != "completed":
                        if planned and done >= planned:
                            self.store.set_run_status(name, "completed", completed_at=last_act or time.time())
                            self.store.add_notice(name, "good", "训练全部 epoch 完成"
                                                  + ("，等待自动评测…" if self.cfg.get("auto_eval", True) else ""))
                        elif fresh:
                            if status not in ("running",):
                                self.store.set_run_status(name, "running")
                        elif status == "running":
                            # 日志停滞：有计划轮数的 ultralytics run → offline（中断）；
                            # 无计划轮数的 mmengine run → completed（自然结束）
                            self.store.set_run_status(name, "completed" if planned is None else "offline",
                                                      completed_at=last_act or time.time())
                # 完成且未评测 → 入队（留出收尾绘图时间）。config.auto_eval=false 时完全不评测；
                # 名称命中 auto_eval_skip 的 run 也跳过（例如与目标分布不可比的中间阶段）
                if self.cfg.get("auto_eval", True):
                    skip = self.cfg.get("auto_eval_skip", [])
                    grace = self.cfg["eval_grace_min"] * 60
                    for name in self.store.benchmarks_needing_eval():
                        if any(p in name for p in skip):
                            continue
                        row = self.store.run(name)
                        if not row:
                            continue
                        last_act = row["last_activity"] or 0
                        if row["status"] == "completed" and time.time() - max(last_act, 0) > grace:
                            self.eval.enqueue(name)
            except Exception:
                pass
            self._stop.wait(15)

    # ------------------------------------------------------------ live
    def live_status(self, run):
        row = self.store.run(run)
        if not row:
            return None
        eps = self.store.epochs(run)
        planned = row["epochs"] or 0
        done = eps[-1]["epoch"] if eps else 0
        durations = []
        for a, b in zip(eps[1:], eps[:-1]):
            if a["time_s"] and b["time_s"]:
                durations.append(a["time_s"] - b["time_s"])
        avg = sorted(durations[-10:])[len(durations[-10:]) // 2] if durations else None
        last_act = row["last_activity"]
        now = time.time()
        cur_elapsed = max(0.0, now - (last_act or now))
        # 批次级进度优先，其次按平均 epoch 时长估算
        frac = None
        if self._heartbeats.get(run):
            b = self.store.batch(run, now - 3600)
            if b:
                cur = [p for p in b if int(p["epoch"] or 0) == done + 1]
                if cur:
                    frac = cur[-1]["done_frac"]
        if frac is None and avg and row["status"] == "running":
            frac = min(0.99, cur_elapsed / avg)
        remain = (planned - done - (frac or 0)) * (avg or 0)
        return {
            "run": row, "epochs_done": done, "planned": planned,
            "avg_epoch_s": avg, "epoch_frac": frac,
            "eta_s": remain if row["status"] == "running" else 0,
            "heartbeat_age": now - self._heartbeats[run] if self._heartbeats.get(run) else None,
            "evaluating": self.eval.evaluating == run,
        }

    def mmengine_loop(self):
        """非 ultralytics run 的 log.txt 增量解析（每行一个 epoch 的 JSON）。"""
        while not self._stop.is_set():
            try:
                for name, tail in list(self._mm_tails.items()):
                    now = time.time()
                    for line in tail.poll():
                        self._ingest_mmengine_line(name, line.strip(), now)
                    # 活动性以 log 文件 mtime 为准——长 epoch（30+ 分钟）期间无新行也算活跃
                    row = self.store.run(name)
                    if row and row["dir"]:
                        try:
                            logp = Path(row["dir"], "log.txt")
                            mt = logp.stat().st_mtime
                            eps = self.store.epochs(name)
                            done = eps[-1]["epoch"] if eps else 0
                            self.store.upsert_run(name=name, epochs_done=done, last_activity=mt)
                        except OSError:
                            pass
            except Exception:
                pass
            self._stop.wait(5)

    def start(self):
        for fn in (self.discovery_loop, self.csv_loop, self.log_loop,
                   self.mmengine_loop, self.watchdog_loop, self.gpu.loop, self.eval.loop):
            threading.Thread(target=fn, daemon=True).start()
