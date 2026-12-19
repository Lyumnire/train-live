#!/usr/bin/env python3
"""生成演示数据：在 demo/runs/ 下伪造 3 个 ultralytics 风格的训练 run（args.yaml + results.csv），
不需要 GPU、不需要真实训练，用来快速预览面板效果。

用法（在面板目录下执行）：
    python demo/make_demo.py
    python server.py --config demo/config.demo.json
然后打开 http://127.0.0.1:8502

run 的状态是靠文件修改时间"演"出来的：
  · demo_yolo11n_baseline     已完成 50 轮，自带一份评测结果（Benchmarks 卡片有内容）
  · demo_yolo11n_p2_finetune  "训练中" 18/50 轮（results.csv 的时间戳是现在；30 分钟后会因日志
                              停滞被判为中断，重新执行本脚本即可）
  · demo_yolo11s_interrupted  训练到 23 轮后中断（时间戳是 3 天前）

演示数据库与日志隔离在 demo/data、demo/logs 下，不会碰面板自己的 config.json 与 data/。
"""

import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent   # demo/
PANEL = HERE.parent                      # 面板目录
RUNS = HERE / "runs"
EPOCH_S = 95                             # 每轮约 95 秒

sys.path.insert(0, str(PANEL))
from evaluators import image_f1  # noqa: E402

CSV_HEADER = ["epoch", "time", "train/box_loss", "train/cls_loss", "train/dfl_loss",
              "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
              "val/box_loss", "val/cls_loss", "val/dfl_loss", "lr/pg0", "lr/pg1", "lr/pg2"]

ARGS = """task: detect
mode: train
model: {model}
data: demo_dataset.yaml
epochs: {epochs}
time: null
patience: 100
batch: 16
imgsz: 640
save: true
save_period: -1
cache: false
device: 0
workers: 8
project: runs
name: {name}
exist_ok: false
pretrained: true
optimizer: auto
verbose: true
seed: 0
deterministic: true
single_cls: false
rect: false
cos_lr: false
close_mosaic: 10
resume: false
amp: true
fraction: 1.0
profile: false
freeze: null
multi_scale: false
val: true
split: val
conf: null
iou: 0.7
max_det: 300
half: false
dnn: false
plots: true
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
warmup_bias_lr: 0.1
box: 7.5
cls: 0.5
dfl: 1.5
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
translate: 0.1
scale: 0.5
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
copy_paste: 0.0
save_dir: runs/{name}
"""


def _ease(x, a, b, k=2.2):
    """x 从 0 到 1 时，取值从 a 平滑趋近到 b。"""
    return a + (b - a) * (1 - (1 - x) ** k)


def _lr(e, planned, lr0=0.01, warm=3):
    """warmup 线性升 + 余弦降至 1%。"""
    if e < warm:
        return lr0 * (e + 1) / warm
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, (e - warm) / max(1, planned - warm))))
    return lr0 * (0.01 + 0.99 * cos)


def make_rows(planned, done, rnd, first_epoch, skill):
    """生成 done 轮的 results.csv 数据行。skill∈[0,1]：模型"好坏"，越高指标越好。"""
    rows, t = [], 0.0
    for e in range(done):
        x = e / max(1, planned - 1)
        j = lambda sd: rnd.gauss(0, sd)  # noqa: E731
        rows.append([
            e + first_epoch, round(t, 3),
            round(_ease(x, 1.35, 0.50) * (1 + j(0.03)), 5),
            round(_ease(x, 2.60, 0.58) * (1 + j(0.04)), 5),
            round(_ease(x, 1.25, 0.96) * (1 + j(0.02)), 5),
            round(min(0.97, _ease(x, 0.50, 0.80 + 0.06 * skill) * (1 + j(0.03))), 5),
            round(min(0.97, _ease(x, 0.55, 0.76 + 0.06 * skill) * (1 + j(0.03))), 5),
            round(min(0.98, _ease(x, 0.42, 0.66 + 0.06 * skill) * (1 + j(0.02))), 5),
            round(min(0.90, _ease(x, 0.21, 0.42 + 0.08 * skill) * (1 + j(0.02))), 5),
            round(_ease(x, 1.45, 0.62) * (1 + j(0.03)), 5),
            round(_ease(x, 2.35, 0.78) * (1 + j(0.04)), 5),
            round(_ease(x, 1.30, 1.05) * (1 + j(0.02)), 5),
            round(_lr(e, planned), 8), round(_lr(e, planned), 8), round(_lr(e, planned) * 100, 6),
        ])
        t += EPOCH_S * rnd.uniform(0.93, 1.07)
    return rows


def write_run(name, model, planned, done, rnd, skill, started_at, csv_at, first_epoch):
    d = RUNS / name
    (d / "weights").mkdir(parents=True, exist_ok=True)
    args_path = d / "args.yaml"
    args_path.write_text(ARGS.format(model=model, epochs=planned, name=name), encoding="utf-8")
    with open(d / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(make_rows(planned, done, rnd, first_epoch, skill))
    best = d / "weights" / "best.pt"
    if done >= planned:
        best.write_text("demo placeholder, not a real model\n", encoding="utf-8")
        os.utime(best, (csv_at, csv_at))
    os.utime(args_path, (started_at, started_at))
    os.utime(d / "results.csv", (csv_at, csv_at))
    return d


def write_benchmark(d, rnd):
    """合成一套图像级预测分数，用内置评测器算出 benchmark.json 与 threshold_sweep.csv。"""
    pos = [min(0.995, max(0.0, rnd.gauss(0.74, 0.15))) for _ in range(210)]
    neg = [rnd.betavariate(1.4, 9.0) for _ in range(290)]
    for _ in range(9):   # 少量难例：很像目标的负样本
        neg[rnd.randrange(len(neg))] = rnd.uniform(0.35, 0.62)
    for _ in range(6):   # 少量难例：很弱的目标
        pos[rnd.randrange(len(pos))] = rnd.uniform(0.05, 0.30)
    gt = {f"img_{i:04d}.jpg": 1 for i in range(len(pos))}
    pred = {f"img_{i:04d}.jpg": s for i, s in enumerate(pos)}
    off = len(pos)
    gt.update({f"img_{off + i:04d}.jpg": 0 for i in range(len(neg))})
    pred.update({f"img_{off + i:04d}.jpg": s for i, s in enumerate(neg)})

    best, records = image_f1.evaluate_dataset(gt, pred, thresh_min=0.01, thresh_max=0.95, thresh_step=0.01)
    rep = {k: best[k] for k in ("threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn",
                                "total_images", "positive_images", "negative_images")}
    (d / "benchmark.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(d / "threshold_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    return rep


def main():
    rnd = random.Random(7)
    for sub in ("runs", "data", "logs"):
        p = HERE / sub
        if p.exists():
            shutil.rmtree(p)
    now = time.time()
    # 1) 已完成的基线：epoch 从 1 起编号（新版 ultralytics）
    d = write_run("demo_yolo11n_baseline", "yolo11n.pt", 50, 50, rnd, 0.4,
                  now - 7200 - 50 * EPOCH_S - 60, now - 7200, 1)
    rep = write_benchmark(d, rnd)
    # 2) 训练中 18/50：results.csv 的时间戳 = 现在
    write_run("demo_yolo11n_p2_finetune", "yolo11n-p2.yaml", 50, 18, rnd, 0.9,
              now - 18 * EPOCH_S - 40, now, 1)
    # 3) 训练到 23/50 中断：epoch 从 0 起编号（旧版 ultralytics），时间戳 = 3 天前
    write_run("demo_yolo11s_interrupted", "yolo11s.pt", 50, 23, rnd, 0.6,
              now - 3 * 86400 - 23 * EPOCH_S, now - 3 * 86400, 0)
    print(f"演示数据已生成：{RUNS}")
    print("启动演示：python server.py --config demo/config.demo.json   然后打开 http://127.0.0.1:8502")
    print(f"（基线 run 的演示评测：F1={rep['f1']:.4f} @ θ*={rep['threshold']}）")


if __name__ == "__main__":
    main()
