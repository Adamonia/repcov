"""Part 3: Friedman test, Nemenyi post-hoc, critical-difference diagram."""
import itertools

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .common import Skip, mean_over_seeds, plt, save_fig, save_table


def cd_value(k, n, alpha=0.05):
    """Nemenyi critical difference (Demsar 2006)."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def own_cd_plot(ranks, cd, out, name):
    """Fallback drawing: average ranks on one axis plus a CD bar."""
    r = ranks.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(r) + 1.5))
    ax.scatter(r.values, range(len(r)), color="black", s=12)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(r.index, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("average rank (1 = best)")
    ax.plot([r.min(), r.min() + cd], [-1, -1], color="black", lw=3)
    ax.text(r.min() + cd, -1, " CD=%.2f" % cd, fontsize=7, va="center")
    save_fig(fig, out, name)


def wilcoxon_holm(piv):
    """Pairwise Wilcoxon signed-rank over datasets, Holm correction."""
    rows = []
    for a, b in itertools.combinations(piv.columns, 2):
        d = piv[a] - piv[b]
        if (d == 0).all():
            stat, p = 0.0, 1.0
        else:
            stat, p = stats.wilcoxon(d)
        rows.append(dict(cfg_a=a, cfg_b=b, n=len(d), mean_diff=d.mean(),
                         stat=stat, p=p))
    t = pd.DataFrame(rows)
    t["p_holm"] = multipletests(t["p"], method="holm")[1]
    t["significant_0.05"] = t["p_holm"] < 0.05
    return t


def best_block(piv):
    """Complete block of datasets x configs with the most cells (>= 3 each).

    Configs missing in some datasets (for example a grid that runs only part of
    the datasets) are handled by choosing the dataset set that shares most configs.
    """
    have = {d: frozenset(piv.columns[piv.loc[d].notna()]) for d in piv.index}
    best, score = None, 0
    for s in set(have.values()):
        ds = [d for d in piv.index if s <= have[d]]
        if len(ds) >= 3 and len(s) >= 3 and len(ds) * len(s) > score:
            best, score = (ds, sorted(s)), len(ds) * len(s)
    if best is None:
        return piv.dropna(axis=1)
    return piv.loc[best[0], best[1]]


def run(df, out):
    m = mean_over_seeds(df)
    m = m[(m.train_frac == 1.0) & (m.corruption == 0)]
    piv = m.pivot_table(index="dataset", columns="cfg", values="macro_f1")
    piv = best_block(piv)
    n, k = piv.shape
    if n < 3 or k < 3:
        raise Skip("need >= 3 datasets and >= 3 configs present in all "
                   "datasets (found %d datasets, %d configs)" % (n, k))
    stat, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    pm = sp.posthoc_nemenyi_friedman(piv)
    cd = cd_value(k, n)
    tab = pd.DataFrame({"cfg": ranks.index, "avg_rank": ranks.values,
                        "mean_macro_f1": piv[ranks.index].mean().values})
    save_table(tab, out, "ranks_average",
               "Average ranks (N=%d datasets, k=%d configs). Friedman "
               "chi2=%.2f, p=%.3g. Nemenyi CD=%.2f" % (n, k, stat, p, cd))
    pm.reset_index().rename(columns={"index": "cfg"}).to_csv(
        out + "/ranks_nemenyi_pvalues.csv", index=False)
    wt = wilcoxon_holm(piv)
    save_table(wt, out, "ranks_wilcoxon_holm",
               "Pairwise Wilcoxon signed-rank over datasets, Holm correction")
    used = "scikit_posthocs"
    try:
        plt.figure(figsize=(10, 0.35 * k + 2), dpi=100)
        sp.critical_difference_diagram(
            ranks, pm.loc[ranks.index, ranks.index],
            color_palette={c: "black" for c in ranks.index})
        save_fig(plt.gcf(), out, "fig_critical_difference")
    except Exception:
        plt.close("all")
        used = "own drawing"
        own_cd_plot(ranks, cd, out, "fig_critical_difference")
    return ["Friedman: chi2=%.2f, p=%.3g (N=%d datasets, k=%d configs)."
            % (stat, p, n, k),
            "Datasets in block: %s." % ", ".join(piv.index),
            "Best average rank: %s (%.2f). CD(0.05)=%.2f. Diagram by %s."
            % (ranks.index[0], ranks.iloc[0], cd, used),
            "Wilcoxon+Holm: %d of %d pairs significant at 0.05 (min possible "
            "p with N=%d is %.3g before correction)."
            % (wt["significant_0.05"].sum(), len(wt), n, 2.0 / 2 ** n)]
