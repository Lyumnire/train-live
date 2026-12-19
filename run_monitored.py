#!/usr/bin/env python3
"""train-live 启动包装器：原样启动训练命令，把 stdout/stderr 实时 tee 到
logs/<name>.log（面板从文件被动接收批次级数据），并写心跳文件。

训练代码零改动：训练进程只是像平常一样打印，甚至感知不到包装器的存在。
退出码原样转发。

用法（在训练项目根目录下执行；<实验名> 必须与训练的 run 目录名一致）：
    python run_monitored.py --name <实验名> -- <原训练命令及其参数>
示例：
    python run_monitored.py --name yolo11n_exp1 -- yolo train model=yolo11n.pt data=coco8.yaml epochs=50
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

DIR = Path(__file__).resolve().parent
LOGS = DIR / "logs"


def heartbeat(path: Path, stop: threading.Event, pid: int):
    while not stop.wait(5.0):
        try:
            json.dump({"alive": True, "t": time.time(), "pid": pid},
                      open(path, "w", encoding="utf-8"))
        except OSError:
            pass


def main():
    argv = sys.argv[1:]
    if "--" in argv:
        idx = argv.index("--")
        pre_args = argv[:idx]
        cmd = argv[idx + 1:]
    else:
        pre_args = argv
        cmd = []

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run 名称，与训练的 run 目录名（ultralytics 的 name）一致")
    args = ap.parse_args(pre_args)
    if not cmd:
        ap.error("缺少训练命令：-- <command...>")

    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{args.name}.log"
    hb_path = LOGS / f"{args.name}.live.json"

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"     # 防止训练脚本打印 emoji/中文时编码崩溃
    env["PYTHONUNBUFFERED"] = "1"         # 实时看到批次输出

    print(f"[train-live] 日志文件: {log_path}")
    print(f"[train-live] 启动训练: {' '.join(cmd)}")
    json.dump({"alive": True, "t": time.time(), "pid": None}, open(hb_path, "w", encoding="utf-8"))

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            bufsize=1, env=env, cwd=os.getcwd())
    json.dump({"alive": True, "t": time.time(), "pid": proc.pid}, open(hb_path, "w", encoding="utf-8"))
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(hb_path, stop, proc.pid), daemon=True).start()

    with open(log_path, "a", encoding="utf-8", errors="replace") as logf:
        logf.write(f"\n# ===== session start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={proc.pid} cmd={' '.join(cmd)} =====\n")
        logf.flush()
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
        except KeyboardInterrupt:
            proc.terminate()
        finally:
            code = proc.wait()
            stop.set()
            json.dump({"alive": False, "t": time.time(), "pid": proc.pid, "exit": code},
                      open(hb_path, "w", encoding="utf-8"))
            logf.write(f"\n# ===== session end {time.strftime('%Y-%m-%d %H:%M:%S')} exit={code} =====\n")
    print(f"[train-live] 训练退出，exit={code}（面板会在收尾后自动更新状态）")
    sys.exit(code)


if __name__ == "__main__":
    main()
