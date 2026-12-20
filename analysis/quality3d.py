"""Three dimensions of quality per setup: clean macro-F1, robustness to unseen words, robustness to domain shift.

Each setup of the shift grid (configs/shift.yaml) that also runs in the main grid gets three scores:
  clean      mean macro-F1 on clean test text (main grid, full training set, mean over datasets and seeds);
  unseen     macro-F1 at 20 % pseudo-words minus clean macro-F1 (main grid; 0 = no loss);
  shift      target macro-F1 minus source macro-F1 (shift grid; mean over the directions of a pair, then pairs).
Each score is then standardised over the setups (z-score), so the three axes have the same scale.
Higher is better on every axis.

Usage: python -m analysis.quality3d --results results --shift results/runs_shift.jsonl --out analysis/out
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GENERAL = {"FacebookAI/roberta-base", "FacebookAI/xlm-roberta-base", "roberta-base", "xlm-roberta-base"}
FAMILY_LABEL = {"sparse": "Sparse", "scratch": "Word models from scratch", "bpe": "BPE models",
                "frozen": "Frozen encoders", "pretrained": "Fine-tuned encoders"}


def _num(x):
    v = pd.to_numeric(x, errors="coerce")
    return v.where(v.notna(), None)


def setup_name(r) -> str:
    """One name per setup, the same in both grids (the general encoder differs by language only)."""
    f = r.rep_family
    if f == "sparse":
        return {"tfidf_word": "TF-IDF words + LR", "tfidf_char": "TF-IDF characters + LR",
                "counts_word": "Word counts + NB"}[r.rep]
    if f == "pretrained":
        return "Fine-tuned encoder"
    if f == "frozen":
        return "Frozen Qwen3-0.6B" if "Qwen3" in str(r.rep) else "Frozen base embedder"
    parts = [r.rep, r.model]
    if r.model == "transformer" and pd.notna(r.heads):
        parts.append(f"h{int(float(r.heads))}")
    if f == "bpe":
        parts.append(f"{int(float(r.bpe_vocab))}")
        return " ".join(parts)
    parts.append(str(r.handling))
    if pd.notna(r.emb_init_std):
        parts.append(f"s{float(r.emb_init_std):g}")
    if pd.notna(r.vocab_cap):
        parts.append(f"cap{int(float(r.vocab_cap))}")
    return " ".join(parts)


def _keep(d: pd.DataFrame) -> pd.DataFrame:
    d = d[(d.rep_family != "pretrained") | d.rep.isin(GENERAL)]
    d = d[~d.rep.astype(str).str.contains("Embedding-4B")]
    d = d.copy()
    d["setup"] = [setup_name(r) for r in d.itertuples()]
    d["family"] = d.rep_family
    return d


def scores(main: pd.DataFrame, shift: pd.DataFrame) -> pd.DataFrame:
    m = _keep(main[pd.to_numeric(main.train_frac) == 1.0])
    m["corruption"] = pd.to_numeric(m.corruption)
    per = m.groupby(["setup", "family", "dataset", "corruption"]).macro_f1.mean().unstack("corruption")
    per = per.dropna(subset=[0.0, 0.2])
    clean = per[0.0].groupby(["setup", "family"]).mean().rename("clean")
    unseen = (per[0.2] - per[0.0]).groupby(["setup", "family"]).mean().rename("unseen")
    s = _keep(shift)
    s["corruption"] = pd.to_numeric(s.corruption)
    sp = s.groupby(["setup", "family", "dataset", "corruption"]).macro_f1.mean().unstack("corruption").dropna()
    sp["drop"] = sp[0.0] - sp[-1.0]
    sp = sp.reset_index()
    sp["pair"] = sp.dataset.str.split("__").str[0]
    shift_s = sp.groupby(["setup", "family", "pair"])["drop"].mean().groupby(["setup", "family"]).mean().rename("shift")
    out = pd.concat([clean, unseen, shift_s], axis=1).dropna().reset_index()
    for c in ("clean", "unseen", "shift"):
        out[f"z_{c}"] = (out[c] - out[c].mean()) / out[c].std(ddof=1)
    return out


def family_centroids(t: pd.DataFrame) -> pd.DataFrame:
    g = t.groupby("family")[["z_clean", "z_unseen", "z_shift"]]
    c = g.mean().join(g.size().rename("n_setups"))
    return c.reset_index()


def plot(t: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"sparse": "#7f7f7f", "scratch": "#1f77b4", "bpe": "#ff7f0e", "frozen": "#2ca02c",
              "pretrained": "#d62728"}
    fig = plt.figure(figsize=(13, 4.2))
    axes = [("z_clean", "z_unseen"), ("z_clean", "z_shift"), ("z_unseen", "z_shift")]
    names = {"z_clean": "Clean macro-F1 (z)", "z_unseen": "Robustness to unseen words (z)",
             "z_shift": "Robustness to domain shift (z)"}
    for i, (x, y) in enumerate(axes):
        ax = fig.add_subplot(1, 3, i + 1)
        for fam, d in t.groupby("family"):
            ax.scatter(d[x], d[y], s=18, alpha=0.75, color=colors[fam], label=FAMILY_LABEL[fam], edgecolor="none")
            ax.scatter(d[x].mean(), d[y].mean(), s=120, marker="X", color=colors[fam], edgecolor="black",
                       linewidth=0.8)
        ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
        ax.axvline(0, color="#cccccc", lw=0.8, zorder=0)
        ax.set_xlabel(names[x])
        ax.set_ylabel(names[y])
        if i == 0:
            ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot3d(t: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"sparse": "#7f7f7f", "scratch": "#1f77b4", "bpe": "#ff7f0e", "frozen": "#2ca02c",
              "pretrained": "#d62728"}
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(projection="3d")
    for fam, d in t.groupby("family"):
        ax.scatter(d.z_clean, d.z_unseen, d.z_shift, s=16, alpha=0.75, color=colors[fam], label=FAMILY_LABEL[fam])
        ax.scatter(d.z_clean.mean(), d.z_unseen.mean(), d.z_shift.mean(), s=140, marker="X", color=colors[fam],
                   edgecolor="black")
    ax.set_xlabel("Clean (z)")
    ax.set_ylabel("Unseen words (z)")
    ax.set_zlabel("Domain shift (z)")
    ax.view_init(elev=22, azim=-58)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(results, shift_path, out_dir) -> pd.DataFrame:
    from scipy.stats import spearmanr
    from .common import load_results
    main, _ = load_results(results)
    shift, _ = load_results(shift_path)
    t = scores(main, shift)
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(o / "quality3d_setups.csv", index=False)
    family_centroids(t).round(3).to_csv(o / "quality3d_families.csv", index=False)
    plot(t, o / "quality3d_pairs.png")
    plot3d(t, o / "quality3d_3d.png")
    for a, b in (("clean", "unseen"), ("clean", "shift"), ("unseen", "shift")):
        r = spearmanr(t[a], t[b])
        print(f"Spearman {a} vs {b} over {len(t)} setups: rho = {r.statistic:.2f}, p = {r.pvalue:.3g}")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--shift", default="results/runs_shift.jsonl")
    ap.add_argument("--out", default="analysis/out")
    a = ap.parse_args(argv)
    run(a.results, a.shift, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
