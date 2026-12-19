#!/usr/bin/env python3
"""内置评测器：图像级 Precision / Recall / F1 + 置信度阈值扫描。

数据约定（与 recorder.EvalWorker 写出的文件格式一致）：
  · GT 文件  ：JSON 对象 {图像文件名: 0|1}，1 = 正样本（图中出现目标类）
  · 预测文件 ：JSON 对象 {图像文件名: 得分}，得分为该图的图像级分数
               （EvalWorker 取"目标类检测框的最大置信度"）
  · 判定规则 ：得分 ≥ θ 判为正。对 [thresh_min, thresh_max] 内的每个 θ 统计
               TP / FP / FN / TN → P / R / F1；θ* = F1 最高的阈值（并列时取最小的 θ）

evaluate_dataset 返回 (best, records)：records 是逐阈值记录的列表；best 是最优阈值
那一条的独立拷贝，外加 total_images / positive_images / negative_images 三个计数。

想用自己的评分逻辑？写一个模块，实现下面同样签名的三个函数，
再把它的路径填进 config.json 的 evaluator，面板其余部分不用改。
"""

import json
from bisect import bisect_left


def load_ground_truth(path):
    """读取 {图像文件名: 0|1}。"""
    with open(path, "r", encoding="utf-8") as f:
        return {str(k): int(v) for k, v in json.load(f).items()}


def load_predictions(path):
    """读取 {图像文件名: float 得分}。"""
    with open(path, "r", encoding="utf-8") as f:
        return {str(k): float(v) for k, v in json.load(f).items()}


def _ge(sorted_scores, theta):
    """升序列表中 ≥ theta 的元素个数。"""
    return len(sorted_scores) - bisect_left(sorted_scores, theta)


def evaluate_dataset(gt, pred, thresh_min=0.01, thresh_max=0.95, thresh_step=0.01):
    """逐阈值扫描，返回 (best, records)。只遍历 GT 里的图像；GT 有而预测缺失的图像按得分 0 处理。"""
    if thresh_step <= 0:
        raise ValueError(f"非法的阈值步长: {thresh_step}")
    n_steps = int(round((thresh_max - thresh_min) / thresh_step))
    if n_steps < 0:
        raise ValueError(f"非法的阈值区间: min={thresh_min} max={thresh_max}")

    pos, neg = [], []
    for name, label in gt.items():
        score = float(pred.get(name, 0.0))
        (pos if int(label) == 1 else neg).append(score)
    pos.sort()
    neg.sort()

    records = []
    for i in range(n_steps + 1):
        theta = round(thresh_min + i * thresh_step, 6)  # 消除浮点步进误差
        tp, fp = _ge(pos, theta), _ge(neg, theta)
        fn, tn = len(pos) - tp, len(neg) - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        records.append({"threshold": theta, "precision": round(precision, 6), "recall": round(recall, 6),
                        "f1": round(f1, 6), "tp": tp, "fp": fp, "fn": fn, "tn": tn})

    # 拷贝一份：best 会被调用方附加字段，不能与 records 里的元素共享引用
    best = dict(max(records, key=lambda r: (r["f1"], -r["threshold"])))
    best.update(total_images=len(pos) + len(neg), positive_images=len(pos), negative_images=len(neg))
    return best, records
