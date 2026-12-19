#!/usr/bin/env python3
"""train-live 面板存储层：SQLite(WAL) 单文件库。所有写入都来自 recorder，
训练目录永远只读。"""

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    name TEXT PRIMARY KEY,
    root TEXT,
    dir TEXT,
    status TEXT,            -- pending / running / completed / offline
    stage TEXT,
    model TEXT,
    data TEXT,
    epochs INTEGER,
    epochs_done INTEGER DEFAULT 0,
    started_at REAL,
    last_activity REAL,
    completed_at REAL,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS epochs (
    run TEXT, epoch INTEGER,
    time_s REAL, box REAL, cls REAL, dfl REAL,
    precision REAL, recall REAL, map50 REAL, map5095 REAL,
    val_box REAL, val_cls REAL, val_dfl REAL, lr REAL,
    PRIMARY KEY (run, epoch)
);
CREATE TABLE IF NOT EXISTS batch_points (
    run TEXT, t REAL,
    epoch REAL, done_frac REAL,
    box REAL, cls REAL, dfl REAL, it_s REAL,
    PRIMARY KEY (run, t)
);
CREATE TABLE IF NOT EXISTS gpu (
    t REAL PRIMARY KEY,
    util REAL, mem_used REAL, mem_total REAL, temp REAL, power REAL
);
CREATE TABLE IF NOT EXISTS notices (
    t REAL PRIMARY KEY,
    run TEXT, level TEXT, text TEXT
);
CREATE TABLE IF NOT EXISTS benchmarks (
    run TEXT PRIMARY KEY,
    status TEXT,            -- pending / running / done / failed / skipped
    theta REAL, precision REAL, recall REAL, f1 REAL,
    tp INTEGER, fp INTEGER, fn INTEGER, tn INTEGER,
    report_json TEXT, created_at REAL, detail TEXT
);
CREATE TABLE IF NOT EXISTS ignored (
    name TEXT PRIMARY KEY
);
"""


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.commit()

    def _exec(self, sql, params=(), fetch=False):
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall() if fetch else None
            self._conn.commit()
            return rows

    # ------------------------------------------------------------ runs
    def upsert_run(self, **kw):
        kw.setdefault("first_seen", None)
        cols = ["name", "root", "dir", "status", "stage", "model", "data",
                "epochs", "epochs_done", "started_at", "last_activity",
                "completed_at", "meta_json"]
        vals = {c: kw.get(c) for c in cols}
        self._exec(
            f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
            f"ON CONFLICT(name) DO UPDATE SET " +
            ",".join(f"{c}=COALESCE(excluded.{c}, {c})" for c in cols if c != "name"),
            [vals[c] for c in cols],
        )

    def touch_run(self, name, t):
        """仅当 run 已由 discovery 建立完整行时更新活动时间。
        绝不凭空创建残缺行（dir=NULL 的行会让整个 run 显示为空）。"""
        self._exec("UPDATE runs SET last_activity=? WHERE name=? AND dir IS NOT NULL", (t, name))

    def runs(self):
        return [dict(r) for r in self._exec(
            "SELECT * FROM runs ORDER BY COALESCE(started_at, 0) DESC, name DESC", fetch=True)]

    def run(self, name):
        rows = self._exec("SELECT * FROM runs WHERE name=?", (name,), fetch=True)
        return dict(rows[0]) if rows else None

    def set_run_status(self, name, status, completed_at=None):
        self._exec("UPDATE runs SET status=?, completed_at=COALESCE(?, completed_at) WHERE name=?",
                   (status, completed_at, name))

    # ----------------------------------------------------------- epochs
    def upsert_epoch(self, run, e):
        self._exec(
            "INSERT OR REPLACE INTO epochs (run,epoch,time_s,box,cls,dfl,precision,recall,"
            "map50,map5095,val_box,val_cls,val_dfl,lr) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run, e["epoch"], e.get("time_s"), e.get("box"), e.get("cls"), e.get("dfl"),
             e.get("precision"), e.get("recall"), e.get("map50"), e.get("map5095"),
             e.get("val_box"), e.get("val_cls"), e.get("val_dfl"), e.get("lr")))

    def epochs(self, run):
        return [dict(r) for r in self._exec(
            "SELECT * FROM epochs WHERE run=? ORDER BY epoch", (run,), fetch=True)]

    # ----------------------------------------------------- batch / gpu
    def add_batch(self, run, t, epoch, done_frac, box, cls, dfl, it_s):
        self._exec("INSERT OR REPLACE INTO batch_points VALUES (?,?,?,?,?,?,?,?)",
                   (run, t, epoch, done_frac, box, cls, dfl, it_s))

    def batch(self, run, since):
        return [dict(r) for r in self._exec(
            "SELECT * FROM batch_points WHERE run=? AND t>=? ORDER BY t", (run, since), fetch=True)]

    def add_gpu(self, t, util, mem_used, mem_total, temp, power):
        self._exec("INSERT OR REPLACE INTO gpu VALUES (?,?,?,?,?,?)",
                   (t, util, mem_used, mem_total, temp, power))

    def gpu(self, since, before=None, max_points=1200):
        if before:
            rows = self._exec("SELECT * FROM gpu WHERE t>=? AND t<=? ORDER BY t", (since, before), fetch=True)
        else:
            rows = self._exec("SELECT * FROM gpu WHERE t>=? ORDER BY t", (since,), fetch=True)
        rows = [dict(r) for r in rows]
        if len(rows) > max_points:  # 均匀降采样
            step = len(rows) / max_points
            rows = [rows[int(i * step)] for i in range(max_points)]
        return rows

    def gpu_latest(self):
        rows = self._exec("SELECT * FROM gpu ORDER BY t DESC LIMIT 1", fetch=True)
        return dict(rows[0]) if rows else None

    def prune_gpu(self, keep_s=14 * 86400):
        cutoff = time.time() - keep_s
        self._exec("DELETE FROM gpu WHERE t<?", (cutoff,))

    # --------------------------------------------------------- notices
    def add_notice(self, run, level, text, t=None):
        self._exec("INSERT OR REPLACE INTO notices VALUES (?,?,?,?)",
                   (t or time.time(), run, level, text))

    def notices(self, limit=60):
        return [dict(r) for r in self._exec(
            "SELECT * FROM notices ORDER BY t DESC LIMIT ?", (limit,), fetch=True)]

    # ------------------------------------------------------ benchmarks
    def set_benchmark(self, run, **kw):
        kw["run"] = run
        cols = ["run", "status", "theta", "precision", "recall", "f1",
                "tp", "fp", "fn", "tn", "report_json", "created_at", "detail"]
        vals = {c: kw.get(c) for c in cols}
        self._exec(
            f"INSERT OR REPLACE INTO benchmarks ({','.join(cols)}) "
            f"VALUES ({','.join('?' * len(cols))})", [vals[c] for c in cols])

    def benchmark(self, run):
        rows = self._exec("SELECT * FROM benchmarks WHERE run=?", (run,), fetch=True)
        d = dict(rows[0]) if rows else None
        if d and d.get("report_json"):
            try:
                d["report"] = json.loads(d["report_json"])
            except Exception:
                d["report"] = None
        return d

    def benchmarks_needing_eval(self):
        rows = self._exec(
            "SELECT r.name FROM runs r LEFT JOIN benchmarks b ON r.name=b.run "
            "WHERE r.status='completed' AND (b.run IS NULL OR b.status IN ('pending'))",
            fetch=True)
        return [r["name"] for r in rows]

    # ---------------------------------------------------------- ignored
    def ignore_run(self, name):
        self._exec("INSERT OR REPLACE INTO ignored VALUES (?)", (name,))

    def is_ignored(self, name):
        return bool(self._exec("SELECT 1 FROM ignored WHERE name=?", (name,), fetch=True))

    def delete_run(self, name):
        for sql in ("DELETE FROM runs WHERE name=?", "DELETE FROM epochs WHERE run=?",
                    "DELETE FROM batch_points WHERE run=?", "DELETE FROM benchmarks WHERE run=?",
                    "DELETE FROM notices WHERE run=?"):
            self._exec(sql, (name,))
