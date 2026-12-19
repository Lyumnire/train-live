/* train-live 前端：5s 轮询 + 本地插值、指标树、多 run 叠加、EMA 平滑、明暗主题。
   图表一律「骨架持久 + setOption 增量更新」——若改成 innerHTML 重建图表容器，页面会周期性闪烁。 */
(() => {
  "use strict";

  // ------------------------------------------------------------ state
  const S = {
    cfg: null, runs: [], sel: null, view: "overview",
    autoSel: true,  // 自动跟随正在训练的 run；用户手动选择后停止跟随
    smooth: 0, log: false, xMode: "step",
    status: null, gpu: [], gpuLatest: null, notices: [], batch: [],
    metricSel: "metrics/mAP50-95(B)", metricRuns: new Set(),
    cmp: new Set(), charts: {}, failures: 0, booted: false,
  };
  const PALETTE = ["#4c8dff", "#41b979", "#d9a13f", "#e5534b", "#9b6ef3", "#2fb5c9", "#e07bbe", "#8a929e"];
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ------------------------------------------------------------ format
  const fnum = (v, d = 2) => v == null || !isFinite(v) ? "—" : Number(v).toFixed(d);
  const fpct = (v, d = 1) => v == null || !isFinite(v) ? "—" : (v * 100).toFixed(d) + "%";
  const fdur = (s) => {
    if (s == null || !isFinite(s)) return "—";
    s = Math.max(0, Math.round(s));
    const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
    if (d) return `${d}d ${String(h).padStart(2, "0")}h`;
    if (h) return `${h}h ${String(m).padStart(2, "0")}m`;
    if (m) return `${m}m`;
    return `${s}s`;
  };
  const fhm = (ts) => ts ? new Date(ts * 1000).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }) : "—";
  const fdate = (ts) => ts ? new Date(ts * 1000).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }) : "—";
  const ago = (ts) => ts ? fdur(Date.now() / 1000 - ts) + "前" : "—";
  const shortData = (d) => d ? String(d).split(/[\\/]/).pop().replace(/\.yaml$/, "") : "—";
  const shortModel = (m) => m ? String(m).split(/[\\/]/).pop().replace(/\.yaml$/, "").replace(/\.pt$/, "") : "—";

  const deltaHTML = (cur, prev, good, fmt) => {
    if (cur == null || prev == null || !isFinite(cur) || !isFinite(prev)) return "";
    const d = cur - prev;
    if (Math.abs(d) < 1e-9) return `<span class="delta">持平</span>`;
    const up = d > 0;
    const tone = good == null ? "" : (good === up ? "good" : "bad");
    return `<span class="delta ${tone}"><span class="arrow">${up ? "▲" : "▼"}</span>${fmt(Math.abs(d))}</span>`;
  };

  // ------------------------------------------------------------ api
  async function api(path, opts) {
    const r = await fetch(path, Object.assign({ cache: "no-store" }, opts));
    if (!r.ok) throw new Error(`${r.status} ${path}`);
    const j = await r.json();
    if (j && j.error) throw new Error(j.error);
    return j;
  }

  // 写操作：自动带上本机保存的写令牌（面板目录 config.json 的 write_token）；
  // 没有/过期（403）时提示输入一次，存入 localStorage 后重试
  async function writeApi(path, opts) {
    const withToken = (o) => Object.assign({}, o, {
      headers: Object.assign({}, (o && o.headers) || {}, { "X-Write-Token": localStorage.getItem("tl-token") || "" }) });
    try {
      return await api(path, withToken(opts));
    } catch (e) {
      if (!/^403\b/.test(e.message)) throw e;   // 不是令牌问题（如 404），原样抛出
      const token = prompt("此操作需要写令牌（面板目录 config.json 里的 write_token）：");
      if (token == null) return null;            // 用户取消
      localStorage.setItem("tl-token", token.trim());
      try {
        return await api(path, withToken(opts));
      } catch (e2) {
        localStorage.removeItem("tl-token");
        alert("写令牌不正确，操作被拒绝。");
        return null;
      }
    }
  }

  // ------------------------------------------------------------ charts
  const isDark = () => document.documentElement.dataset.theme !== "light";
  const ax = () => ({
    axisLine: { lineStyle: { color: isDark() ? "#262c35" : "#e2e6eb" } },
    axisLabel: { color: isDark() ? "#8b94a1" : "#5f6873", fontSize: 10 },
    splitLine: { lineStyle: { color: isDark() ? "#1b1f26" : "#eef0f4" } },
  });
  const tip = { trigger: "axis", backgroundColor: isDark() ? "#1b1f26" : "#fff", borderColor: isDark() ? "#262c35" : "#e2e6eb",
    textStyle: { color: isDark() ? "#e6e9ee" : "#171b21", fontSize: 11 } };

  const ema = (arr, a) => {
    if (!a) return arr;
    let m = null;
    return arr.map((v) => { if (v == null) return v; m = m == null ? v : m + a * (v - m); return m; });
  };

  function mkChart(container) {
    // 复用同一 DOM 上已有的实例：poll 周期只 setOption 更新数据，画布平滑过渡不闪
    let c = echarts.getInstanceByDom(container);
    if (!c) c = echarts.init(container, null, { renderer: "canvas" });
    S.charts[container.__cid || (container.__cid = "c" + Math.random().toString(36).slice(2))] = c;
    return c;
  }
  function lineOpt({ series, x = null, fmt = (v) => fnum(v, 3), xTimes = null, markX = null, legend = true }) {
    const A = ax();
    return {
      animation: false, grid: { left: 44, right: 12, top: legend ? 32 : 12, bottom: 24 },
      legend: legend ? { type: "scroll", top: 0, left: 0, icon: "rect", itemWidth: 9, itemHeight: 9,
        textStyle: { color: isDark() ? "#8b94a1" : "#5f6873", fontSize: 10 }, itemGap: 12 } : undefined,
      tooltip: tip,
      xAxis: Object.assign({ type: xTimes ? "time" : "category", data: x || undefined,
        axisLabel: Object.assign({}, A.axisLabel, xTimes ? { formatter: (v) => fhm(v / 1000) } : {}) }, A),
      yAxis: Object.assign({ type: "value", scale: S.log, log: S.log ? 10 : undefined }, A),
      series: series.map((s, i) => ({
        name: s.name, type: "line", showSymbol: false, data: s.data, step: false,
        lineStyle: { width: 1.6, color: s.color || PALETTE[i % 8] }, itemStyle: { color: s.color || PALETTE[i % 8] },
        connectNulls: true,
        markLine: markX && i === 0 ? { symbol: "none", silent: true, label: { formatter: "θ*=" + markX, color: "#d9a13f", fontSize: 10 },
          lineStyle: { color: "#d9a13f", type: "dashed" }, data: [{ xAxis: S.xMode === "step" ? null : null }] } : undefined,
      })),
    };
  }
  // markLine on category x needs index; simpler: extra scatter point
  function thetaMarker(theta, min, max) {
    if (theta == null) return [];
    return [{ value: [theta, null], symbol: "none" }];
  }

  function fillSweepChart(c, sweep, theta) {
    if (!sweep || !sweep.length) { c.clear(); return; }
    const xs = sweep.map((r) => r.threshold);
    const A = ax();
    c.setOption({
      animation: false, grid: { left: 44, right: 14, top: 28, bottom: 26 },
      legend: { top: 0, left: 0, icon: "rect", itemWidth: 9, itemHeight: 9,
        textStyle: { color: isDark() ? "#8b94a1" : "#5f6873", fontSize: 10 } },
      tooltip: Object.assign({}, tip, { valueFormatter: (v) => fnum(v, 3) }),
      xAxis: Object.assign({ type: "category", data: xs, name: "阈值 θ", nameTextStyle: { color: "#8b94a1" } }, A),
      yAxis: Object.assign({ type: "value", min: 0, max: 1 }, A),
      series: [
        { name: "F1", type: "line", data: sweep.map((r) => r.f1), showSymbol: false, lineStyle: { width: 2, color: "#4c8dff" }, itemStyle: { color: "#4c8dff" } },
        { name: "Precision", type: "line", data: sweep.map((r) => r.precision), showSymbol: false, lineStyle: { width: 1.4, color: "#41b979" }, itemStyle: { color: "#41b979" } },
        { name: "Recall", type: "line", data: sweep.map((r) => r.recall), showSymbol: false, lineStyle: { width: 1.4, color: "#d9a13f" }, itemStyle: { color: "#d9a13f" },
          markPoint: theta != null ? { symbol: "circle", symbolSize: 7, itemStyle: { color: "#d9a13f" },
            data: [{ coord: [xs.indexOf(theta) >= 0 ? xs.indexOf(theta) : 0, sweep.find((r) => r.threshold === theta)?.recall ?? 0] }] } : undefined },
      ],
    });
  }

  // ------------------------------------------------------------ helpers
  const statusText = { running: "训练中", completed: "已完成", offline: "中断/停滞", pending: "准备中" };
  const runBy = (n) => S.runs.find((r) => r.name === n);

  async function loadRuns() {
    const j = await api("/api/runs");
    // 时间倒序（新训练在最前）——与服务端排序一致
    S.runs = j.runs.sort((a, b) => (b.started_at || 0) - (a.started_at || 0) || (a.name < b.name ? -1 : 1));
    // 自动跟随：只要存在正在训练/排队的 run，选中它（用户手动选择后停止跟随）
    const active = S.runs.find((r) => r.status === "running" || r.status === "pending");
    if (S.autoSel && active) {
      if (S.sel !== active.name) S.sel = active.name;
    } else if (!S.sel && S.runs.length) {
      S.sel = S.runs[0].name;
    }
    if (S.sel && !runBy(S.sel)) S.sel = S.runs.length ? S.runs[0].name : null;
  }

  function runPicker(host) {
    const sel = el("select");
    sel.className = "seg run-picker";
    sel.style.cssText = "padding:5px 8px;background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:6px;font-size:12px";
    fillPicker(sel);
    sel.addEventListener("change", () => { S.sel = sel.value; S.autoSel = false; route(); });
    host.appendChild(sel);
  }

  function fillPicker(sel) {
    sel.innerHTML = "";
    S.runs.forEach((r) => {
      const o = el("option", null, `${r.name} · ${statusText[r.status] || r.status}`);
      o.value = r.name;
      sel.appendChild(o);
    });
    sel.value = S.sel || "";
  }

  // 页面久开时新 run 也要出现在下拉框里：run 集合或状态变化即重建选项
  function refreshPicker() {
    document.querySelectorAll("select.run-picker").forEach((sel) => {
      const names = S.runs.map((r) => `${r.name}:${r.status}`).join("|");
      if (sel.dataset.names !== names) {
        sel.dataset.names = names;
        fillPicker(sel);
      } else if (sel.value !== (S.sel || "")) {
        sel.value = S.sel || "";
      }
    });
  }

  // ------------------------------------------------------------ overview
  function renderOverview(root) {
    root.innerHTML = "";
    if (!S.runs.length) {
      root.appendChild(el("div", "empty card", "暂未发现任何训练 run "));
      return;
    }
    const head = el("div", "controls");
    runPicker(head);
    root.appendChild(head);

    const status = el("div", "card");
    status.id = "ov-status";
    root.appendChild(status);

    const kv = el("div", "kv"); kv.id = "ov-kv"; root.appendChild(kv);

    root.appendChild(el("div", "section-title", "GPU Status"));
    const gpuCard = el("div", "card");
    gpuCard.innerHTML = `<div class="card-head"><div class="card-title">GPU0</div><div class="card-note" id="ov-gpu-note"></div></div><div id="ov-gpu" class="chart-body large"></div>`;
    root.appendChild(gpuCard);

    root.appendChild(el("div", "section-title", "训练曲线"));
    const grid = el("div", "chart-grid");
    grid.id = "ov-grid";
    root.appendChild(grid);

    root.appendChild(el("div", "section-title", "Benchmarks"));
    const bench = el("div", "card");
    bench.id = "ov-bench";
    root.appendChild(bench);

    root.appendChild(el("div", "section-title", "Notices"));
    const feed = el("div", "card");
    feed.innerHTML = `<div id="ov-feed" class="feed-list"></div>`;
    root.appendChild(feed);
  }

  const PINNED = ["train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "metrics/mAP50-95(B)", "metrics/mAP50(B)", "metrics/precision(B)", "metrics/recall(B)", "lr/pg0", "epoch/time_s"];
  const PIN_LABEL = { "train/box_loss": "train box_loss", "train/cls_loss": "train cls_loss", "train/dfl_loss": "train dfl_loss",
    "val/box_loss": "val box_loss", "val/cls_loss": "val cls_loss", "val/dfl_loss": "val dfl_loss",
    "metrics/mAP50-95(B)": "mAP50-95", "metrics/mAP50(B)": "mAP50", "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall", "lr/pg0": "lr", "epoch/time_s": "累计时长(s)" };

  async function updateOverview() {
    const run = runBy(S.sel);
    if (!run) return;
    const st = await api(`/api/status?run=${encodeURIComponent(S.sel)}`);
    S.status = st;
    const done = st.epochs_done, planned = st.planned || run.epochs || 0;

    // ---- status card
    const elStatus = $("ov-status");
    const stateCls = st.evaluating ? "evaluating" : (run.status || "pending");
    const stateTxt = st.evaluating ? "自动评测中" : (statusText[run.status] || run.status);
    const overall = planned ? Math.min(1, done / planned) : 0;
    const frac = st.epoch_frac;
    const eta = st.eta_s;
    const elp = st.run.completed_at ? st.run.completed_at - st.run.started_at : Date.now() / 1000 - (st.run.started_at || 0);
    elStatus.innerHTML = `
      <div class="status-line">
        <span class="status-name"><b class="mono">${esc(S.sel)}</b><span class="state-pill ${stateCls}">${esc(stateTxt)}</span></span>
        <span class="big">${done}<small> / ${planned || "?"} epoch</small></span>
        <span class="clock-col"><span class="mono">${fdur(elp)}</span><span class="started">开始于 ${fdate(st.run.started_at)}</span></span>
        <span class="clock-col"><span class="mono">${run.status === "running" && eta ? fdur(eta) : (run.status === "running" && st.avg_epoch_s ? "≈" + fdur(st.avg_epoch_s) + "/轮" : "—")}</span>
          <span class="started">${run.status === "running" && eta ? "预计完成 " + new Date(Date.now() + eta * 1000).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }) : (run.status === "running" && st.avg_epoch_s ? "按当前节奏推算" : "&nbsp;")}</span></span>
      </div>
      <div class="progress-wrap">
        <div class="prog-row"><span>总进度</span><div class="prog-track"><div class="prog-fill" style="width:${(overall * 100).toFixed(1)}%"></div></div>
          <span class="eta">${planned ? fpct(overall) + " · 剩余 " + Math.max(0, planned - done) + " epoch" : `已完成 ${done} 轮 · 计划轮数未知`}</span></div>
        <div class="prog-row"><span>当前 epoch</span><div class="prog-track"><div class="prog-fill" style="width:${((frac || 0) * 100).toFixed(1)}%; background:var(--good)"></div></div>
          <span class="eta">${frac != null ? fpct(frac) + " · " + (st.avg_epoch_s ? "均 " + fdur(st.avg_epoch_s) + "/epoch" : "") : (run.status === "running" ? "估算中…" : "—")}</span></div>
      </div>`;

    // ---- kv
    const e = st.last_epoch || {};
    const prev = { ...(st.last_epoch || {}) };
    const kv = $("ov-kv");
    const gpu = st.gpu;
    const lastB = S.batch.length ? S.batch[S.batch.length - 1] : null;
    const bm = st.benchmark;
    const tiles = [
      ["mAP50-95", fnum(e.map5095, 3), deltaHTML(e.map5095, prev.map5095, true, (v) => fnum(v, 3))],
      ["mAP50", fnum(e.map50, 3), deltaHTML(e.map50, prev.map50, true, (v) => fnum(v, 3))],
      ["Precision", fnum(e.precision, 3), ""],
      ["Recall", fnum(e.recall, 3), ""],
      ["F1 @ θ*", bm && bm.status === "done" ? `${fnum(bm.f1, 4)} <span class="unit">θ*=${bm.theta}</span>` : (bm ? (bm.status === "running" ? "评测中…" : "—") : "—"), ""],
      ["GPU 利用率", gpu ? fpct(gpu.util / 100, 0) : "—", ""],
      ["显存", gpu ? `${(gpu.mem_used / 1024).toFixed(1)}<span class="unit">/ ${(gpu.mem_total / 1024).toFixed(1)}G</span>` : "—", ""],
      ["it/s", lastB && lastB.it_s ? fnum(lastB.it_s, 1) : "—", ""],
      ["box_loss", fnum(e.box, 3), deltaHTML(e.box, null, false, (v) => fnum(v, 3))],
      ["温度", gpu ? `${gpu.temp}<span class="unit">°C</span>` : "—", ""],
    ];
    kv.innerHTML = tiles.map(([k, v, d]) => `<div><div class="k">${k}</div><b>${v}</b>${d}</div>`).join("");

    // ---- gpu chart
    const g = await api(`/api/gpu?seconds=1800`);
    S.gpu = g.samples; S.gpuLatest = g.latest;
    $("ov-gpu-note").textContent = g.ok ? `${fhm(Date.now() / 1000)} 更新` : "nvidia-smi 不可用";
    const gc = mkChart($("ov-gpu"));
    const t = g.samples.map((s) => s.t * 1000);
    gc.setOption({
      animation: false, grid: { left: 40, right: 56, top: 26, bottom: 24 },
      legend: { top: 0, left: 0, icon: "rect", itemWidth: 9, itemHeight: 9, textStyle: { color: "#8b94a1", fontSize: 10 } },
      tooltip: tip,
      xAxis: Object.assign({ type: "time" }, ax(), { axisLabel: Object.assign({}, ax().axisLabel, { formatter: (v) => fhm(v / 1000) }) }),
      yAxis: [
        Object.assign({ type: "value", max: 100, axisLabel: { formatter: "{value}%" } }, ax()),
        Object.assign({ type: "value", axisLabel: { formatter: (v) => (v / 1024).toFixed(0) + "G" } }, ax()),
      ],
      series: [
        { name: "利用率%", type: "line", data: g.samples.map((s) => [s.t * 1000, s.util]), showSymbol: false, lineStyle: { width: 1.4, color: "#4c8dff" }, itemStyle: { color: "#4c8dff" } },
        { name: "温度°C", type: "line", yAxisIndex: 0, data: g.samples.map((s) => [s.t * 1000, s.temp]), showSymbol: false, lineStyle: { width: 1.2, color: "#d9a13f" }, itemStyle: { color: "#d9a13f" } },
        { name: "功耗W", type: "line", yAxisIndex: 1, data: g.samples.map((s) => [s.t * 1000, s.power]), showSymbol: false, lineStyle: { width: 1.2, color: "#41b979" }, itemStyle: { color: "#41b979" } },
        { name: "显存MB", type: "line", yAxisIndex: 1, data: g.samples.map((s) => [s.t * 1000, s.mem_used]), showSymbol: false, lineStyle: { width: 1.2, color: "#9b6ef3" }, itemStyle: { color: "#9b6ef3" }, areaStyle: { opacity: .12, color: "#9b6ef3" } },
      ],
    }, true);

    // ---- pinned charts（骨架持久复用，poll 只 setOption → 不闪）
    const sr = await api(`/api/series?run=${encodeURIComponent(S.sel)}&tags=${PINNED.join(",")}`);
    S._ovSeries = sr;  // 供卡片点击放大时取最新数据（骨架复用后闭包不能捕获旧值）
    const gridEl = $("ov-grid");
    PINNED.forEach((tag) => {
      const vals = sr.series[tag] || [];
      let card = gridEl.querySelector(`[data-tag="${tag}"]`);
      if (!card) {
        card = el("article", "card chart-card");
        card.dataset.tag = tag;
        card.innerHTML = `<div class="card-head"><div class="card-title">${PIN_LABEL[tag] || tag}</div>
          <div class="val"></div></div><div class="chart-body"></div>`;
        card.addEventListener("click", () => openModal(PIN_LABEL[tag] || tag,
          [{ name: S.sel, data: (S._ovSeries.series[tag] || []) }], S._ovSeries.steps));
        gridEl.appendChild(card);
      }
      const last = vals.filter((v) => v != null).slice(-1)[0];
      const prevV = (() => { const a = vals.filter((v) => v != null); return a.length > 1 ? a[a.length - 2] : null; })();
      const goodUp = tag.includes("mAP") || tag.includes("precision") || tag.includes("recall");
      card.querySelector(".val").innerHTML = `${fnum(last, 3)}${deltaHTML(last, prevV, goodUp, (v) => fnum(v, 3))}`;
      mkChart(card.querySelector(".chart-body")).setOption(
        lineOpt({ series: [{ name: tag, data: ema(vals, S.smooth) }], x: sr.steps, legend: false }), true);
    });

    // ---- benchmark
    const bench = $("ov-bench");
    const b = await api(`/api/benchmark?run=${encodeURIComponent(S.sel)}`);
    if (!b || b.status === "none") {
      const state = S.cfg && S.cfg.auto_eval === false ? "off" : "none";
      if (bench.dataset.state !== state) {
        bench.dataset.state = state;
        bench.innerHTML = `<div class="empty">${state === "off" ? "自动评测已关闭（config.json 中 auto_eval=false）" : "尚未评测"}</div>`;
      }
    } else if (b.status === "done") {
      if (bench.dataset.state !== "done") {
        bench.dataset.state = "done";
        bench.innerHTML = `
        <div class="status-line" style="margin-bottom:6px">
          <span class="status-name"><b class="mono">图像级评测</b><span class="state-pill completed">完成</span></span>
          <span class="big bm-big"></span>
          <span class="dim bm-sub" style="font-size:12px"></span>
        </div>
        <div id="bm-sweep" class="chart-body large"></div>
        <div class="card-note" style="margin-top:6px">阈值扫描：图像得分 = 目标类检测框的最大置信度；逐阈值统计图像级 P/R/F1，θ* 为 F1 最高的阈值</div>`;
      }
      bench.querySelector(".bm-big").innerHTML = `${fnum(b.f1, 4)}<small> F1 @ θ*=${b.theta}</small>`;
      bench.querySelector(".bm-sub").textContent = `P=${fnum(b.precision, 4)} · R=${fnum(b.recall, 4)} · TP=${b.tp} FP=${b.fp} FN=${b.fn} TN=${b.tn} · ${b.detail || ""}`;
      fillSweepChart(mkChart($("bm-sweep")), b.sweep, b.theta);
    } else {
      bench.dataset.state = b.status;
      bench.innerHTML = `<div class="empty">评测状态：${esc(b.status)} ${esc(b.detail || "")} ${b.status === "failed" ? '· <a id="bm-go" href="#">重试</a>' : ""}</div>`;
      const go = $("bm-go");
      if (go) go.addEventListener("click", async (ev) => { ev.preventDefault(); await writeApi("/api/eval", { method: "POST", body: JSON.stringify({ run: S.sel }), headers: { "Content-Type": "application/json" } }); updateOverview(); });
    }

    // ---- notices（内容无变化时不重建 DOM，保住滚动位置）
    const feed = $("ov-feed");
    const sig = JSON.stringify(S.notices);
    if (feed.dataset.sig !== sig) {
      feed.dataset.sig = sig;
      feed.innerHTML = S.notices.map((n) => `<div class="tl-item"><span class="tl-time">${ago(n.t)}</span>
        <span class="lvl ${n.level}">${n.level === "good" ? "完成" : n.level === "bad" ? "异常" : "信息"}</span>
        ${n.run ? `<span class="run-tag">${esc(n.run)}</span>` : ""}<span>${esc(n.text)}</span></div>`).join("") || `<div class="empty">暂无事件</div>`;
    }
  }

  // ------------------------------------------------------------ metrics
  const METRIC_TAGS = ["metrics/mAP50-95(B)", "metrics/mAP50(B)", "metrics/precision(B)", "metrics/recall(B)",
    "train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss", "val/cls_loss", "val/dfl_loss", "lr/pg0", "epoch/time_s"];
  const GPU_TAGS = ["gpu/util", "gpu/mem_used", "gpu/temp", "gpu/power"];
  const TAG_LABEL = { ...PIN_LABEL, "gpu/util": "GPU 利用率%", "gpu/mem_used": "显存 MB", "gpu/temp": "温度°C", "gpu/power": "功耗 W" };

  function renderMetrics(root) {
    root.innerHTML = "";
    const head = el("div", "controls");
    runPicker(head);
    const smooth = el("div", "slider");
    smooth.innerHTML = `<span>平滑</span><input type="range" min="0" max="0.9" step="0.05" value="${S.smooth}"><output>${S.smooth || "关"}</output>`;
    smooth.querySelector("input").addEventListener("input", (ev) => { S.smooth = parseFloat(ev.target.value); smooth.querySelector("output").textContent = S.smooth || "关"; renderMetricChart(); });
    head.appendChild(smooth);
    const logSeg = el("div", "seg");
    logSeg.innerHTML = `<button data-v="0" class="${!S.log ? "active" : ""}">线性</button><button data-v="1" class="${S.log ? "active" : ""}">对数</button>`;
    logSeg.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { S.log = b.dataset.v === "1"; logSeg.querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b)); renderMetricChart(); }));
    head.appendChild(logSeg);
    root.appendChild(head);

    const layout = el("div", "metrics-layout");
    const tree = el("div", "card tree");
    tree.id = "mt-tree";
    const right = el("div");
    right.id = "mt-right";
    layout.append(tree, right);
    root.appendChild(layout);
    buildTree(tree);
  }

  function buildTree(host) {
    host.innerHTML = "";
    const groups = { 检测指标: METRIC_TAGS.filter((t) => t.startsWith("metrics")), 训练损失: METRIC_TAGS.filter((t) => t.startsWith("train")), 验证损失: METRIC_TAGS.filter((t) => t.startsWith("val")), 其他: ["lr/pg0", "epoch/time_s"], GPU: GPU_TAGS };
    Object.entries(groups).forEach(([g, tags], gi) => {
      const d = el("div", "group" + (gi === 0 ? " open" : ""));
      d.innerHTML = `<div class="group-head"><span>${g}</span><span class="faint">${tags.length}</span></div><div class="leaves"></div>`;
      const lv = d.querySelector(".leaves");
      tags.forEach((t) => {
        const leaf = el("div", "leaf" + (t === S.metricSel ? " active" : ""), TAG_LABEL[t] || t);
        leaf.addEventListener("click", () => { S.metricSel = t; buildTree(host); renderMetricChart(); });
        lv.appendChild(leaf);
      });
      d.querySelector(".group-head").addEventListener("click", () => d.classList.toggle("open"));
      host.appendChild(d);
    });
    const right = $("mt-right");
    right.innerHTML = `<div class="card"><div class="card-head"><div class="card-title" id="mt-title"></div>
      <div class="card-note" id="mt-note"></div></div><div id="mt-chart" class="chart-body large"></div>
      <div class="controls" id="mt-cmp" style="margin-top:8px"></div></div>`;
    renderMetricChart();
  }

  async function renderMetricChart() {
    const tag = S.metricSel;
    $("mt-title").textContent = TAG_LABEL[tag] || tag;
    const runs = [S.sel, ...[...S.metricRuns]];
    let data, x;
    if (GPU_TAGS.includes(tag)) {
      const g = await api("/api/gpu?seconds=3600");
      const key = tag.replace("gpu/", "");
      data = [{ name: S.sel, data: g.samples.map((s) => [s.t * 1000, s[key]]) }];
      x = "time";
      $("mt-note").textContent = "GPU 指标为面板启动后的全局采样";
    } else {
      data = [];
      let maxN = 0;
      for (const r of runs.filter(Boolean)) {
        const sr = await api(`/api/series?run=${encodeURIComponent(r)}&tags=${tag}`);
        const vals = ema(sr.series[tag] || [], S.smooth);
        maxN = Math.max(maxN, vals.length);
        data.push({ name: r, data: vals, color: PALETTE[S.runs.findIndex((x) => x.name === r) % 8] });
      }
      const base = await api(`/api/series?run=${encodeURIComponent(S.sel)}&tags=epoch/time_s`);
      // x 轴取所有叠加 run 的最长 epoch 数（epoch 按序号对齐），避免长序列被截断
      x = S.xMode === "time" ? (base.series["epoch/time_s"] || []) : Array.from({ length: maxN }, (_, i) => i + 1);
      $("mt-note").textContent = "";
    }
    const c = mkChart($("mt-chart"));
    c.setOption(lineOpt({ series: data, x: GPU_TAGS.includes(tag) ? undefined : x, xTimes: GPU_TAGS.includes(tag) }), true);
    // 对比选择
    const cmp = $("mt-cmp");
    if (!GPU_TAGS.includes(tag)) {
      cmp.innerHTML = `<span class="dim">叠加其他 run：</span>` + S.runs.filter((r) => r.name !== S.sel).map((r) =>
        `<label class="check"><input type="checkbox" data-run="${esc(r.name)}" ${S.metricRuns.has(r.name) ? "checked" : ""}>${esc(r.name)}</label>`).join("");
      cmp.querySelectorAll("input").forEach((i) => i.addEventListener("change", () => {
        if (i.checked) S.metricRuns.add(i.dataset.run); else S.metricRuns.delete(i.dataset.run);
        renderMetricChart();
      }));
    }
  }

  // ------------------------------------------------------------ archive
  function renderArchive(root) {
    root.innerHTML = `<div class="card table-wrap" id="ar-table"></div><div id="ar-cmp"></div>`;
    updateArchive();
  }

  function updateArchive() {
    const host = $("ar-table");
    if (!host) return;
    // 数据无变化时不重建表格（保住勾选状态与选择文本），对比图另行增量更新
    const sig = JSON.stringify(S.runs.map((r) => [r.name, r.status, r.epochs_done, r.benchmark && r.benchmark.status]));
    if (host.dataset.sig === sig) { renderCompare(); return; }
    host.dataset.sig = sig;
    const rows = S.runs.map((r, i) => {
      const dur = (r.completed_at || r.last_activity) && r.started_at ? (r.completed_at || r.last_activity) - r.started_at : null;
      return `<tr class="clickable" data-run="${esc(r.name)}">
        <td><span class="st-dot ${r.status}"></span>${esc(r.name)}</td>
        <td>${esc(shortModel(r.model))}</td>
        <td class="dim">${esc(shortData(r.data))}</td>
        <td class="num">${r.epochs_done || 0}/${r.epochs || "?"}</td>
        <td class="num">${fnum(r.best_map5095, 3)}</td>
        <td class="num">${r.benchmark && r.benchmark.status === "done" ? fnum(r.benchmark.f1, 4) : "—"}</td>
        <td class="num">${r.benchmark && r.benchmark.status === "done" ? r.benchmark.theta : "—"}</td>
        <td class="num dim">${fdur(dur)}</td>
        <td class="num dim">${fdate(r.completed_at || r.last_activity)}</td>
        <td><input type="checkbox" data-run="${esc(r.name)}" ${S.cmp.has(r.name) ? "checked" : ""}></td>
        <td><button class="icon-btn del" data-run="${esc(r.name)}" title="从存档移除">✕</button></td>
      </tr>`;
    }).join("");
    host.innerHTML = `<table><thead><tr><th>Run</th><th>模型</th><th>数据集</th><th class="num">Epochs</th><th class="num">Best mAP50-95</th><th class="num">F1@θ*</th><th class="num">θ*</th><th class="num">时长</th><th class="num">更新</th><th>对比</th><th></th></tr></thead><tbody>${rows || `<tr><td colspan="11" class="empty">暂无存档</td></tr>`}</tbody></table>`;
    host.querySelectorAll("tr.clickable").forEach((tr) => tr.addEventListener("click", (ev) => {
      if (ev.target.tagName === "INPUT") return;
      S.sel = tr.dataset.run; S.autoSel = false; route(); window.scrollTo(0, 0);
    }));
    host.querySelectorAll("input[type=checkbox]").forEach((i) => i.addEventListener("change", () => {
      if (i.checked) S.cmp.add(i.dataset.run); else S.cmp.delete(i.dataset.run);
      renderCompare();
    }));
    host.querySelectorAll("button.del").forEach((b) => b.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (!confirm(`从面板存档删除 ${b.dataset.run}？\n（磁盘上的训练文件不会被删，且不会再自动导入）`)) return;
      await writeApi(`/api/run?run=${encodeURIComponent(b.dataset.run)}`, { method: "DELETE" });
      S.cmp.delete(b.dataset.run);
      await loadRuns();
      updateArchive();
    }));
    renderCompare();
  }

  const CMP_TAGS = ["metrics/mAP50-95(B)", "metrics/mAP50(B)", "train/box_loss", "val/box_loss"];

  async function renderCompare() {
    const host = $("ar-cmp");
    if (!host) return;
    const runs = [...S.cmp];
    const key = runs.join("|");
    if (runs.length < 1) { host.innerHTML = ""; host.dataset.key = ""; return; }
    if (host.dataset.key !== key) {  // 选择集变化才重建骨架，poll 更新只 setOption → 不闪
      host.dataset.key = key;
      host.innerHTML = `<div class="section-title">对比 · ${runs.length} 个 run</div><div class="grid2" id="cmp-grid"></div><div class="card cmp-row" id="cmp-f1"></div>`;
      const grid0 = $("cmp-grid");
      for (const tag of CMP_TAGS) {
        const card = el("article", "card chart-card");
        card.dataset.tag = tag;
        card.innerHTML = `<div class="card-head"><div class="card-title">${TAG_LABEL[tag] || tag}</div></div><div class="chart-body"></div>`;
        grid0.appendChild(card);
      }
    }
    const grid = $("cmp-grid");
    for (const tag of CMP_TAGS) {
      const card = grid.querySelector(`[data-tag="${tag}"]`);
      if (!card) continue;
      const series = [];
      let maxN = 0;
      for (const r of runs) {
        const sr = await api(`/api/series?run=${encodeURIComponent(r)}&tags=${tag}`);
        const vals = ema(sr.series[tag] || [], S.smooth);
        maxN = Math.max(maxN, vals.length);
        series.push({ name: r, data: vals, color: PALETTE[S.runs.findIndex((x) => x.name === r) % 8] });
      }
      const steps = Array.from({ length: maxN }, (_, i) => i + 1);
      mkChart(card.querySelector(".chart-body")).setOption(lineOpt({ series, x: steps, legend: runs.length > 1 }), true);
    }
    const f1host = $("cmp-f1");
    const f1runs = runs.map((r) => runBy(r)).filter((r) => r && r.benchmark && r.benchmark.status === "done");
    const f1key = f1runs.map((r) => r.name).join("|");
    if (f1host.dataset.f1key !== f1key) {
      f1host.dataset.f1key = f1key;
      if (f1runs.length) {
        f1host.innerHTML = `<div class="card-title" style="margin-bottom:6px">图像级 F1 对比（θ* 最优阈值）</div><div id="cmp-f1-chart" style="height:180px"></div>`;
        mkChart($("cmp-f1-chart")).setOption({
          animation: false, grid: { left: 44, right: 14, top: 12, bottom: 56 }, tooltip: tip,
          xAxis: Object.assign({ type: "category", data: f1runs.map((r) => r.name), axisLabel: { rotate: 30, fontSize: 10 } }, ax()),
          yAxis: Object.assign({ type: "value", min: 0, max: 1 }, ax()),
          series: [{ type: "bar", data: f1runs.map((r) => ({ value: r.benchmark.f1, itemStyle: { color: PALETTE[S.runs.findIndex((x) => x.name === r.name) % 8] } })), barMaxWidth: 34 }],
        }, true);
      } else {
        f1host.innerHTML = `<div class="empty">所选 run 暂无已完成的图像级评测</div>`;
      }
    }
  }

  // ------------------------------------------------------------ about
  async function renderAbout(root) {
    root.innerHTML = `
      <div class="section-title">about</div>
      <div class="card" style="padding:24px 26px">
        <div class="hero-line big">训练指标实时可见，训练代码零改动。</div>
        <div class="hero-line">被动读取训练日志：epoch 曲线 · 批次级实时流 · GPU 状态 · 自动评测 · 历史存档对比</div>
        <div class="hero-line dim" id="ab-repo"></div>
      </div>
      <div class="section-title">训练配置</div><div id="ab-cfg"></div>`;
    const repo = S.cfg && S.cfg.repo_url;
    if (repo) $("ab-repo").innerHTML = `开源地址：<a href="${esc(repo)}" target="_blank" rel="noopener">${esc(repo)}</a>`;
    if (!S.sel) return;
    try {
      const m = await api(`/api/meta?run=${encodeURIComponent(S.sel)}`);
      const host = $("ab-cfg");
      const a = m.args || {};
      const group = (title, obj) => {
        const d = el("details", "cfg");
        d.innerHTML = `<summary>${esc(title)}</summary><div class="cfg-body"><div class="cfg-grid">${
          Object.entries(obj || {}).map(([k, v]) => `<div><span>${esc(k)}</span> ${esc(typeof v === "object" ? JSON.stringify(v) : v)}</div>`).join("")}</div></div>`;
        return d;
      };
      const keys = Object.keys(a);
      const split = (pred) => Object.fromEntries(keys.filter(pred).map((k) => [k, a[k]]));
      host.append(
        group("run / 数据", split((k) => ["model", "data", "epochs", "batch", "imgsz", "device", "workers", "project", "name", "save_dir", "task", "mode"].includes(k))),
        group("优化器 / 学习率", split((k) => ["optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "cos_lr", "patience", "amp", "seed", "deterministic"].includes(k))),
        group("增强", split((k) => ["mosaic", "close_mosaic", "mixup", "copy_paste", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "fliplr", "flipud", "erasing"].includes(k))),
      );
      if (m.meta && m.meta.environment) {
        const env = m.meta.environment;
        const d = el("details", "cfg");
        d.innerHTML = `<summary>训练环境（experiment_meta.json）</summary><div class="cfg-body"><div class="cfg-grid">${
          Object.entries(env).map(([k, v]) => `<div><span>${esc(k)}</span> ${esc(String(v))}</div>`).join("")}</div></div>`;
        host.append(d);
      }
    } catch (e) { /* ignore */ }
  }

  // ------------------------------------------------------------ modal
  function openModal(title, series, x) {
    $("modal-title").textContent = title;
    $("modal-desc").textContent = S.sel || "";
    $("modal").classList.remove("hidden");
    const prevM = echarts.getInstanceByDom($("modal-chart"));
    if (prevM) prevM.dispose();
    const c = echarts.init($("modal-chart"));
    c.setOption(lineOpt({ series: series.map((s) => ({ ...s, data: ema(s.data, S.smooth) })), x, legend: series.length > 1 }));
    const close = () => { $("modal").classList.add("hidden"); c.dispose(); };
    $("modal").querySelectorAll("[data-close]").forEach((b) => b.onclick = close);
  }

  // ------------------------------------------------------------ shell
  function applyTheme() {
    const q = new URLSearchParams(location.search).get("theme");
    const t = (q === "light" || q === "dark") ? q
      : (localStorage.getItem("tl-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
    document.documentElement.dataset.theme = t;
  }

  function route(keepView) {
    Object.values(S.charts).forEach((c) => c.dispose());
    S.charts = {};
    history.replaceState(null, "", "#" + S.view + (S.sel ? "/" + encodeURIComponent(S.sel) : ""));
    ["overview", "metrics", "archive", "about"].forEach((v) => {
      $(`view-${v}`).classList.toggle("hidden", v !== S.view);
      document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("active", a.dataset.view === S.view));
    });
    const root = $(`view-${S.view}`);
    if (S.view === "overview") { renderOverview(root); updateOverview(); }
    if (S.view === "metrics") renderMetrics(root);
    if (S.view === "archive") renderArchive(root);
    if (S.view === "about") renderAbout(root);
  }

  async function poll() {
    try {
      await loadRuns();
      if (!S.cfg) S.cfg = await api("/api/config");
      if (!S.booted) { S.booted = true; route(); }
      refreshPicker();
      const nn = await api("/api/notices");
      S.notices = nn.notices;
      if (S.view === "overview") await updateOverview();
      if (S.view === "archive") updateArchive();
      S.failures = 0;
      $("status-pill").classList.add("hidden");
    } catch (e) {
      S.failures += 1;
      if (S.failures >= 2) $("status-pill").classList.remove("hidden");
    }
  }

  function tickClock() {
    const n = S.runs.filter((r) => r.status === "running").length;
    const active = S.status && S.status.evaluating ? " · 评测中" : "";
    $("nav-status").textContent = `${n} 个训练进行中${active} · ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`;
  }

  // ------------------------------------------------------------ boot
  window.addEventListener("error", (e) => {
    $("status-pill").textContent = "JS错误: " + e.message;
    $("status-pill").classList.remove("hidden");
  });
  window.addEventListener("unhandledrejection", (e) => {
    $("status-pill").textContent = "JS错误: " + (e.reason && e.reason.message ? e.reason.message : e.reason);
    $("status-pill").classList.remove("hidden");
  });
  applyTheme();
  const h0 = (location.hash || "").replace("#", "").replace(/^\//, "").split("/");
  if (["overview", "metrics", "archive", "about"].includes(h0[0])) S.view = h0[0];
  if (h0[1]) S.sel = decodeURIComponent(h0[1]);  // 深链仅作初始提示；有训练进行时自动跟随优先生效
  $("theme-toggle").addEventListener("click", () => {
    document.documentElement.dataset.theme = isDark() ? "light" : "dark";
    localStorage.setItem("tl-theme", document.documentElement.dataset.theme);
    route();
  });
  document.querySelectorAll("#tabs a").forEach((a) => a.addEventListener("click", () => { S.view = a.dataset.view; route(); }));
  window.addEventListener("resize", () => Object.values(S.charts).forEach((c) => c.resize()));
  poll();
  setInterval(poll, 5000);
  tickClock();
  setInterval(tickClock, 1000);
})();
