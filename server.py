#!/usr/bin/env python3
"""train-live 面板服务：FastAPI + 静态前端。
启动：python server.py   （浏览器访问 http://127.0.0.1:8501）
首次启动会由 config.example.json 生成 config.json，并写入一个随机的 write_token。
可选：python server.py --config <路径> 使用另一份配置（多项目 / 演示隔离）。"""

import argparse
import json
import secrets
import shutil
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

if sys.platform == "win32":
    # Proactor 循环在客户端断开时会抛 ConnectionResetError 噪音，换 Selector 消除
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from recorder import Recorder  # noqa: E402



def load_config(path: Path) -> dict:
    """读取配置；文件不存在时从 config.example.json 生成一份，并补上随机 write_token。
    面板一旦能被局域网/公网访问，写操作就必须有令牌——所以默认按最坏情况设防。"""
    if not path.exists():
        example = DIR / "config.example.json"
        if not example.exists():
            sys.exit(f"[train-live] 找不到配置文件 {path}，且模板 {example} 不存在")
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(example.read_text(encoding="utf-8"))
        if not cfg.get("write_token"):
            cfg["write_token"] = secrets.token_urlsafe(24)
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[train-live] 已生成配置文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_args():
    # parse_known_args：被 uvicorn 等启动器以 "server:app" 方式导入时，忽略不属于本服务的参数
    ap = argparse.ArgumentParser(description="train-live 面板服务")
    ap.add_argument("--config", default=str(DIR / "config.json"),
                    help="配置文件路径（默认：面板目录下的 config.json）")
    return ap.parse_known_args()[0]


cfg = load_config(Path(_parse_args().config))
rec = Recorder(cfg, DIR)


@asynccontextmanager
async def lifespan(app):
    rec.start()
    yield


app = FastAPI(title="train-live", lifespan=lifespan)


@app.middleware("http")
async def no_cache_middleware(request, call_next):
    # 面板迭代频繁：静态资源与 API 一律 no-cache，杜绝浏览器启发式缓存导致"改了不生效"
    resp = await call_next(request)
    p = request.url.path
    if p == "/" or p.startswith("/static") or p.startswith("/api"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


EPOCH_TAGS = {
    "train/box_loss": "box", "train/cls_loss": "cls", "train/dfl_loss": "dfl",
    "val/box_loss": "val_box", "val/cls_loss": "val_cls", "val/dfl_loss": "val_dfl",
    "metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map5095",
    "lr/pg0": "lr", "epoch/time_s": "time_s",
}


@app.get("/api/config")
def api_config():
    return {"port": cfg["port"], "title": "train-live",
            "auto_eval": bool(cfg.get("auto_eval", True)), "repo_url": cfg.get("repo_url")}


def require_write(x_write_token: str = Header(default="")):
    """面板公开直播后的写保护：修改类操作必须携带 X-Write-Token（config.json 的 write_token）。
    公网观众只能读——不能删档、不能触发评测、不能发公告。"""
    expected = cfg.get("write_token")
    if expected and not secrets.compare_digest(x_write_token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(403, "缺少或错误的 X-Write-Token（见 AGENT_INSTRUCTIONS.md）")


@app.get("/api/runs")
def api_runs():
    out = []
    for row in rec.store.runs():
        eps = rec.store.epochs(row["name"])
        bm = rec.store.benchmark(row["name"])
        best = max((e["map5095"] or 0) for e in eps) if eps else None
        out.append({
            "name": row["name"], "status": row["status"], "stage": row["stage"],
            "model": row["model"], "data": row["data"], "dir": row["dir"],
            "epochs": row["epochs"], "epochs_done": row["epochs_done"],
            "started_at": row["started_at"], "last_activity": row["last_activity"],
            "completed_at": row["completed_at"],
            "best_map5095": best,
            "final_map50": eps[-1]["map50"] if eps else None,
            "final_map5095": eps[-1]["map5095"] if eps else None,
            "benchmark": {k: bm[k] for k in ("status", "theta", "precision", "recall", "f1")} if bm else None,
        })
    return {"runs": out}


@app.get("/api/status")
def api_status(run: str):
    live = rec.live_status(run)
    if not live:
        raise HTTPException(404, "run not found")
    eps = rec.store.epochs(run)
    live["last_epoch"] = eps[-1] if eps else None
    live["gpu"] = rec.gpu.latest
    live["gpu_ok"] = rec.gpu.ok
    bm = rec.store.benchmark(run)
    live["benchmark"] = bm
    return live


@app.get("/api/series")
def api_series(run: str, tags: str):
    eps = rec.store.epochs(run)
    steps = [e["epoch"] for e in eps]
    out = {}
    for t in [x for x in tags.split(",") if x]:
        col = EPOCH_TAGS.get(t)
        out[t] = [e.get(col) for e in eps] if col else None
    return {"steps": steps, "series": out}


@app.get("/api/batch")
def api_batch(run: str, seconds: int = 1800):
    return {"points": rec.store.batch(run, time.time() - seconds)}


@app.get("/api/gpu")
def api_gpu(seconds: int = 1800):
    return {"samples": rec.store.gpu(time.time() - seconds), "latest": rec.gpu.latest,
            "ok": rec.gpu.ok}


@app.get("/api/benchmark")
def api_benchmark(run: str):
    bm = rec.store.benchmark(run)
    if not bm:
        return {"status": "none"}
    sweep = None
    row = rec.store.run(run) or {}
    csv_path = Path(row["dir"]) / "threshold_sweep.csv" if row.get("dir") else None
    if csv_path and csv_path.exists():
        lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) > 1:
            keys = lines[0].split(",")
            sweep = [dict(zip(keys, [float(x) for x in ln.split(",")])) for ln in lines[1:]]
    return {k: v for k, v in bm.items() if k != "report_json"} | {"sweep": sweep}


@app.get("/api/notices")
def api_notices(limit: int = 60):
    return {"notices": rec.store.notices(limit)}


@app.post("/api/notices", dependencies=[Depends(require_write)])
def api_post_notice(body: dict):
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "text required")
    rec.store.add_notice(body.get("run"), body.get("level", "info"), text)
    return {"ok": True}


@app.post("/api/eval", dependencies=[Depends(require_write)])
def api_eval(body: dict):
    run = body.get("run")
    if not rec.store.run(run):
        raise HTTPException(404, "run not found")
    rec.store.set_benchmark(run, status="pending", detail="手动触发评测")
    rec.eval.enqueue(run)
    return {"ok": True}


@app.delete("/api/run", dependencies=[Depends(require_write)])
def api_delete_run(run: str):
    """从面板存档移除一个 run（磁盘文件不动），并永久忽略其再导入。"""
    if not rec.store.run(run):
        raise HTTPException(404, "run not found")
    rec.store.delete_run(run)
    rec.store.ignore_run(run)
    rec.store.add_notice(None, "info", f"已从面板存档移除 run：{run}（磁盘文件未动，且不再自动导入）")
    return {"ok": True}


@app.get("/api/meta")
def api_meta(run: str):
    """训练配置与环境信息（args.yaml + experiment_meta.json）。"""
    row = rec.store.run(run)
    if not row:
        raise HTTPException(404, "run not found")
    d = Path(row["dir"])
    args_y = {}
    try:
        import yaml
        args_y = yaml.safe_load(open(d / "args.yaml", "r", encoding="utf-8"))
    except Exception:
        pass
    meta = {}
    if (d / "experiment_meta.json").exists():
        try:
            meta = json.load(open(d / "experiment_meta.json", "r", encoding="utf-8"))
        except Exception:
            pass
    return {"args": args_y, "meta": meta}


web = DIR / "web"
if (web / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(web)), name="static")

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")


@app.exception_handler(Exception)
def err_handler(request, exc):
    return JSONResponse(status_code=500, content={"error": str(exc)})


if __name__ == "__main__":
    import uvicorn
    lan = cfg["host"] in ("0.0.0.0", "::")
    print(f"[train-live] 面板已启动：http://127.0.0.1:{cfg['port']}"
          + (f"（局域网设备访问 http://<本机IP>:{cfg['port']}）" if lan else ""))
    uvicorn.run(app, host=cfg["host"], port=cfg["port"], log_level="warning")
