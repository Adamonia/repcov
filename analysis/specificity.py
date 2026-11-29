"""Part 7: per-dataset dose-response slope vs domain_specificity."""
import numpy as np
import pandas as pd
from scipy import stats

from .common import Skip, plt, save_fig, save_table


def within_slopes(d):
    """Slope of macro-F1 on under5_rate after removing config means."""
    d = d.dropna(subset=["under5_rate", "macro_f1"]).copy()
    for c in ["under5_rate", "macro_f1"]:
        d[c + "_c"] = d[c] - d.groupby(["dataset", "cfg"])[c].transform("mean")
    rows = []
    for ds, g in d.groupby("dataset"):
        den = (g["under5_rate_c"] ** 2).sum()
        if den < 1e-12:
            continue
        rows.append(dict(dataset=ds, slope=(g["under5_rate_c"] * g["macro_f1_c"]).sum() / den,
                         domain_specificity=g["domain_specificity"].mean(), n=len(g)))
    return pd.DataFrame(rows)


def run(df, out):
    subsets = {"all": df, "scratch": df[df.rep_family == "scratch"]}
    allrows, lines = [], []
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, (name, d) in zip(axes, subsets.items()):
        t = within_slopes(d).dropna()
        if len(t) < 4:
            ax.set_title("%s: too few datasets" % name)
            continue
        rho, p = stats.spearmanr(t.domain_specificity, t.slope)
        t["subset"] = name
        t["spearman_rho"], t["spearman_p"] = rho, p
        allrows.append(t)
        ax.scatter(t.domain_specificity, t.slope, color="black")
        for r in t.itertuples():
            ax.annotate(r.dataset, (r.domain_specificity, r.slope), fontsize=6)
        ax.set_title("%s: rho=%.2f, p=%.2g" % (name, rho, p), fontsize=9)
        ax.set_xlabel("domain_specificity")
        ax.set_ylabel("within-config slope of macro-F1 on under5_rate")
        lines.append("Spearman rho (%s) between slope and domain_specificity: "
                     "%.3f (p=%.3g, %d datasets)." % (name, rho, p, len(t)))
    if not allrows:
        plt.close(fig)
        raise Skip("need at least 4 datasets with a slope and domain_specificity")
    fig.tight_layout()
    save_fig(fig, out, "fig_specificity")
    save_table(pd.concat(allrows), out, "specificity", "Slope vs domain_specificity")
    return lines
