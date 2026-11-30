"""Part 8: timing and energy benchmark (results/timing/*.jsonl), with a session correction.

The benchmark ran in two sessions (an unplanned power-off on 28 Nov 2026 at 02:57). The second session
was faster on the same setups. The correction: for each metric, the session factor = median over the
(dataset, setup) pairs measured in both sessions of mean(session 2) / mean(session 1). Session-1 rows
are multiplied by that factor, so all rows are on the session-2 level. The raw values are kept;
the corrected values are the columns that end in _adj.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .common import Skip, save_table

SESSION2_START = "2026-11-28T02:00"          # UTC; the restart after the power-off
METRICS = ["train_wall_s", "train_s_per_epoch", "train_gpu_energy_above_idle_J", "infer_wall_s",
           "infer_docs_per_s", "infer_gpu_energy_above_idle_J", "latency_ms_p50", "latency_ms_p95"]


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "timing", "*.jsonl")))
    rows = [json.loads(line) for f in files for line in open(f, encoding="utf-8") if line.strip()]
    if not rows:
        raise Skip("no timing rows")
    d = pd.DataFrame(rows)
    d = d[d.status == "ok"].copy()
    d["setup"] = (d["rep"].str.split("/").str[-1] + " " + d["model"]
                  + d["handling"].fillna("").map(lambda h: " " + h if h else ""))
    d["session"] = np.where(d["timestamp"] >= SESSION2_START, 2, 1)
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


def run(results_dir, out):
    d = load(results_dir)
    f = session_factors(d)
    fac = dict(zip(f.metric, f.factor)) if len(f) else {}
    for m in METRICS:
        d[m + "_adj"] = np.where(d["session"] == 1, d[m] * fac.get(m, 1.0), d[m])
    s = d.groupby("setup").agg(
        macro_f1=("macro_f1", "mean"), train_s=("train_wall_s_adj", "median"),
        train_gpu_kJ=("train_gpu_energy_above_idle_J_adj", "median"),
        infer_docs_per_s=("infer_docs_per_s_adj", "median"), latency_ms_p50=("latency_ms_p50_adj", "median"),
        peak_vram_mb=("peak_vram_mb", "median"), n=("seed", "size")).sort_values("macro_f1", ascending=False)
    s["train_gpu_kJ"] = s["train_gpu_kJ"] / 1000.0
    save_table(f, out, "timing_session_factors",
               "Session factor per metric: median of mean(session 2) / mean(session 1) over pairs measured in both")
    save_table(s.reset_index(), out, "timing_summary",
               "Timing benchmark per setup (session-corrected medians over 4 datasets x 3 seeds; F1 = mean)")
    lines = ["Rows: %d (session 1: %d, session 2: %d)." % (len(d), (d.session == 1).sum(), (d.session == 2).sum())]
    for r in f.itertuples():
        lines.append("  session factor %s: %.3f (IQR %.3f-%.3f, %d pairs)" % (r.metric, r.factor, r.q25, r.q75, r.n_pairs))
    top = s.index[0]
    lines.append("Best mean macro-F1: %s (%.3f), median training %.0f s." % (top, s.loc[top, "macro_f1"], s.loc[top, "train_s"]))
    return lines
