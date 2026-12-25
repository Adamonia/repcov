"""Figures 3, 4 and 5 of the article.   python -m analysis.figures --results results --out output"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import setups as S  # noqa: E402
from .tables import Data, changes, ranks  # noqa: E402

LABEL = {"sparse": "Sparse", "scratch": "Word", "bpe": "BPE", "frozen": "Frozen", "pretrained": "Fine-tuned"}
COLOR = {"sparse": "#7f7f7f", "scratch": "#1f77b4", "bpe": "#ff7f0e", "frozen": "#2ca02c", "pretrained": "#d62728"}


def figure_3(x: Data):
    """The three dimensions of quality for the setups of the shift test, as z-scores (higher is better)."""
    s = S.scores(x.grid, x.shift)
    s = s.assign(unseen=-s.loss_unseen, shift_=-s.loss_shift)[["clean", "unseen", "shift_"]]
    z = (s - s.mean()) / s.std(ddof=1)
    family = S.with_setup(x.shift).drop_duplicates("setup").set_index("setup").rep_family
    title = {"clean": "Clean macro-F1 (z)", "unseen": "Robustness to unseen words (z)", "shift_": "Robustness to domain shift (z)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (a, b) in zip(axes, (("clean", "unseen"), ("clean", "shift_"), ("unseen", "shift_"))):
        for f, d in z.groupby(family):
            ax.scatter(d[a], d[b], s=18, alpha=0.75, color=COLOR[f], label=LABEL[f])
            ax.scatter(d[a].mean(), d[b].mean(), s=120, marker="X", color=COLOR[f], edgecolor="black")
        ax.set(xlabel=title[a], ylabel=title[b])
    axes[0].legend(frameon=False, fontsize=8)
    return fig


def figure_4(x: Data):
    """Mean rank of each setup on clean text, with the Nemenyi critical difference from the best setup."""
    t = ranks(x)
    best, cd = t.mean_rank.min(), t.attrs["critical_difference"]
    fig, ax = plt.subplots(figsize=(8, 11))
    ax.scatter(t.mean_rank, range(len(t)), color=t.rep_family.map(COLOR), s=22)
    ax.plot([best, best + cd], [-1.5, -1.5], color="black", lw=3)
    ax.set_yticks(range(len(t)), t.setup, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean rank (1 = best)")
    return fig


def figure_5(x: Data):
    """Change from the clean text to rho = 0.2 in the same trained model: median and interquartile range."""
    c = changes(x.grid)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3), sharey=True)
    for ax, (col, title) in zip(axes, (("under5_rate", "Share of rare units"), ("fertility", "Pieces per word"),
                                       ("macro_f1", "Macro-F1"))):
        for i, f in enumerate(LABEL):
            v = c.loc[c.rep_family == f, col].dropna()
            if len(v) and not (col == "fertility" and f in ("sparse", "scratch")):
                ax.plot([v.quantile(0.25), v.quantile(0.75)], [i, i], color=COLOR[f], lw=2)
                ax.scatter(v.median(), i, color=COLOR[f], zorder=3)
        ax.axvline(0, color="#cccccc", zorder=0)
        ax.set_xlabel(f"{title}, change")
    axes[0].set_yticks(range(len(LABEL)), LABEL.values())
    axes[0].invert_yaxis()
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="output")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x = Data(a.results)
    for make in (figure_3, figure_4, figure_5):
        fig = make(x)
        fig.tight_layout()
        fig.savefig(out / f"{make.__name__}.png", dpi=200)
        plt.close(fig)
        print(f"{make.__name__}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
