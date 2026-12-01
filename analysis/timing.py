"""Part 8: timing and energy benchmark (results/timing/*.jsonl).

There are two runs of the same benchmark plan.
- Run 1 (timing_pc.jsonl) was cut by an unplanned power-off on 28 Nov 2026 at 02:57, so it has two
  sessions. The second session was faster on the same setups.
- Run 2 (timing_pc_run2.jsonl, 28-29 Nov 2026) ran all repetitions in one session.

Run 2 is the primary result: raw values, no correction. Run 1 is kept as a check of the session
correction. For each metric, the session factor = median over the (dataset, setup) pairs measured in
both sessions of mean(session 2) / mean(session 1). Session-1 rows of run 1 are multiplied by that
factor (columns that end in _adj). The check compares run 1, raw and corrected, with run 2.
Without run 2, the corrected run 1 is the result.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .common import Skip, save_table

SESSION2_START = "2026-11-28T02:00"          # UTC; the restart after the power-off in run 1
RUN2_FILE = "timing_pc_run2.jsonl"           # the rerun in one session
METRICS = ["train_wall_s", "train_s_per_epoch", "train_gpu_energy_above_idle_J", "infer_wall_s",
           "infer_docs_per_s", "infer_gpu_energy_above_idle_J", "latency_ms_p50", "latency_ms_p95"]
CHECK_METRICS = ["train_wall_s", "train_gpu_energy_above_idle_J", "infer_docs_per_s", "latency_ms_p50"]


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "timing", "*.jsonl")))
    rows = []
    for f in files:
        run = 2 if os.path.basename(f) == RUN2_FILE else 1
        for line in open(f, encoding="utf-8"):
            if line.strip():
                rows.append(dict(json.loads(line), run=run))
    if not rows:
        raise Skip("no timing rows")
    d = pd.DataFrame(rows)
    d = d[d.status == "ok"].copy()
    d["setup"] = (d["rep"].str.split("/").str[-1] + " " + d["model"]
                  + d["handling"].fillna("").map(lambda h: " " + h if h else ""))
    d["session"] = np.where((d["run"] == 1) & (d["timestamp"] >= SESSION2_START), 2, 1)
    return d


def session_factors(d):
    rows = []
    for m in METRICS:
        g = d.groupby(["dataset", "setup", "session"])[m].mean().unstack("session")
        if 1 not in g or 2 not in g:
            continue
        g = g.dropna()
        g = g[(g[1] > 0) & (g[2] > 0)]
        r = (g[2] / g[1]).values
        if len(r):
            rows.append(dict(metric=m, factor=float(np.median(r)), n_pairs=len(r),
                             q25=float(np.percentile(r, 25)), q75=float(np.percentile(r, 75))))
    return pd.DataFrame(rows)


def summarise(d, suffix=""):
    s = d.groupby("setup").agg(
        macro_f1=("macro_f1", "mean"), train_s=("train_wall_s" + suffix, "median"),
        train_gpu_kJ=("train_gpu_energy_above_idle_J" + suffix, "median"),
        infer_docs_per_s=("infer_docs_per_s" + suffix, "median"),
        latency_ms_p50=("latency_ms_p50" + suffix, "median"),
        peak_vram_mb=("peak_vram_mb", "median"), n=("seed", "size")).sort_values("macro_f1", ascending=False)
    s["train_gpu_kJ"] = s["train_gpu_kJ"] / 1000.0
    return s


def run_check(r1, r2):
    """Per setup and metric: medians of run 2, run 1 raw and run 1 corrected, and their ratios."""
    rows = []
    for m in CHECK_METRICS:
        a = r2.groupby("setup")[m].median()
        raw = r1.groupby("setup")[m].median()
        adj = r1.groupby("setup")[m + "_adj"].median()
        for setup in a.index.intersection(raw.index):
            if a[setup] > 0:
                rows.append(dict(setup=setup, metric=m, run2=a[setup], run1_raw=raw[setup], run1_adj=adj[setup],
                                 ratio_raw=raw[setup] / a[setup], ratio_adj=adj[setup] / a[setup]))
    return pd.DataFrame(rows)


def run(results_dir, out):
    d = load(results_dir)
    r1, r2 = d[d["run"] == 1].copy(), d[d["run"] == 2].copy()
    lines = []
    if len(r1):
        f = session_factors(r1)
        fac = dict(zip(f.metric, f.factor)) if len(f) else {}
        for m in METRICS:
            r1[m + "_adj"] = np.where(r1["session"] == 1, r1[m] * fac.get(m, 1.0), r1[m])
        save_table(f, out, "timing_session_factors",
                   "Run 1: session factor per metric, median of mean(session 2) / mean(session 1) over pairs")
        lines.append("Run 1 rows: %d (session 1: %d, session 2: %d)."
                     % (len(r1), (r1.session == 1).sum(), (r1.session == 2).sum()))
        for r in f.itertuples():
            lines.append("  session factor %s: %.3f (IQR %.3f-%.3f, %d pairs)"
                         % (r.metric, r.factor, r.q25, r.q75, r.n_pairs))
    if len(r2):
        s = summarise(r2)
        caption = "Timing benchmark per setup, run 2 (one session, raw medians over 4 datasets x 3 seeds; F1 = mean)"
        lines.append("Run 2 rows: %d (one session, no correction). Run 2 is the primary result." % len(r2))
        if len(r1):
            c = run_check(r1, r2)
            save_table(c, out, "timing_run_check",
                       "Run 1 (raw and session-corrected) against run 2: medians per setup and their ratios")
            for m, g in c.groupby("metric", sort=False):
                lines.append("  check %s: run 1 / run 2, median over setups: raw %.3f, corrected %.3f; "
                             "median |ratio - 1|: raw %.3f, corrected %.3f"
                             % (m, g.ratio_raw.median(), g.ratio_adj.median(),
                                (g.ratio_raw - 1).abs().median(), (g.ratio_adj - 1).abs().median()))
    else:
        s = summarise(r1, "_adj")
        caption = "Timing benchmark per setup (session-corrected medians over 4 datasets x 3 seeds; F1 = mean)"
    save_table(s.reset_index(), out, "timing_summary", caption)
    top = s.index[0]
    lines.append("Best mean macro-F1: %s (%.3f), median training %.0f s."
                 % (top, s.loc[top, "macro_f1"], s.loc[top, "train_s"]))
    return lines
