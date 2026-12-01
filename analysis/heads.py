"""Part 4: gain of zero and unk_trained over random_rows vs log2(heads)."""
import numpy as np
import pandas as pd
from scipy import stats

from .common import (H_RANDOM, H_UNK_TRAINED, H_ZERO, TRANSFORMER_MODEL, Skip, plt, save_fig, save_table, style)

PAIR = ["dataset", "emb_init_std", "heads", "seed", "train_frac", "corruption"]


def ci_t(v):
    v = np.asarray(v, float)
    n = len(v)
    if n < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return v.mean() - h, v.mean() + h


def p_t(v):
    """Two-sided one-sample t-test of the mean against zero."""
    v = np.asarray(v, float)
    return float(stats.ttest_1samp(v, 0.0).pvalue) if len(v) >= 2 else np.nan


def slope(df):
    """OLS slope of gain on log2(heads), 95 % CI from the t distribution, and its p-value."""
    if df["log2h"].nunique() < 2 or len(df) < 3:
        return np.nan, np.nan, np.nan, np.nan
    r = stats.linregress(df["log2h"], df["gain"])
    h = stats.t.ppf(0.975, len(df) - 2) * r.stderr
    return r.slope, r.slope - h, r.slope + h, r.pvalue


def _one(df, out, sfx):
    t = df[df["model"].str.lower().str.contains(TRANSFORMER_MODEL) & df["heads"].notna()]
    p = t.pivot_table(index=PAIR, columns="handling", values="macro_f1")
    if H_RANDOM not in p or p.shape[0] == 0:
        raise Skip("no Transformer runs with random_rows")
    gains = []
    for hd in [H_ZERO, H_UNK_TRAINED]:
        if hd in p:
            g = (p[hd] - p[H_RANDOM]).dropna().rename("gain").reset_index()
            g["handling"] = hd
            gains.append(g)
    if not gains:
        raise Skip("no Transformer runs with zero or unk_trained")
    g = pd.concat(gains)
    if g["heads"].nunique() < 2:
        raise Skip("need at least 2 values of heads")
    # One gain per seed: mean over fractions and corruptions.
    s = g.groupby(["dataset", "handling", "heads", "seed"], as_index=False)["gain"].mean()
    s["log2h"] = np.log2(s["heads"])
    rows = []
    for (ds, hd, h), x in s.groupby(["dataset", "handling", "heads"]):
        lo, hi = ci_t(x.gain)
        rows.append(dict(dataset=ds, handling=hd, heads=h, n_seeds=len(x),
                         gain=x.gain.mean(), ci_low=lo, ci_high=hi, p=p_t(x.gain)))
    for (hd, h), x in s.groupby(["handling", "heads"]):
        lo, hi = ci_t(x.gain)
        rows.append(dict(dataset="POOLED", handling=hd, heads=h, n_seeds=len(x),
                         gain=x.gain.mean(), ci_low=lo, ci_high=hi, p=p_t(x.gain)))
    tab = pd.DataFrame(rows)
    save_table(tab, out, "heads_gain" + sfx, "Gain over random_rows (Transformer)")
    srows = []
    for hd, x in s.groupby("handling"):
        sl, lo, hi, p = slope(x)
        srows.append(dict(dataset="POOLED", handling=hd, slope_per_doubling=sl,
                          ci_low=lo, ci_high=hi, p=p, n=len(x)))
        for ds, y in x.groupby("dataset"):
            sl, lo, hi, p = slope(y)
            srows.append(dict(dataset=ds, handling=hd, slope_per_doubling=sl,
                              ci_low=lo, ci_high=hi, p=p, n=len(y)))
    st = pd.DataFrame(srows)
    save_table(st, out, "heads_slopes" + sfx, "Gain slope per doubling of heads")
    hds = sorted(tab.handling.unique())
    fig, axes = plt.subplots(1, len(hds), figsize=(4 * len(hds), 3), squeeze=False,
                             sharey=True)
    for ax, hd in zip(axes[0], hds):
        for i, (ds, x) in enumerate(tab[tab.handling == hd].groupby("dataset")):
            if ds == "POOLED":
                continue
            ax.plot(np.log2(x.heads), x.gain, color="0.7", lw=0.8)
        x = tab[(tab.handling == hd) & (tab.dataset == "POOLED")]
        ax.errorbar(np.log2(x.heads), x.gain,
                    yerr=[x.gain - x.ci_low, x.ci_high - x.gain],
                    color="black", marker="o", capsize=3, lw=1.5)
        ax.axhline(0, color="0.5", ls=":")
        ax.set_title("%s minus random_rows" % hd, fontsize=9)
        ax.set_xlabel("log2(heads)")
    axes[0][0].set_ylabel("gain in macro-F1")
    fig.tight_layout()
    save_fig(fig, out, "fig_heads" + sfx)
    pooled = st[st.dataset == "POOLED"]
    return ["Gain slope per doubling of heads, pooled%s: " % sfx + "; ".join(
        "%s %.4f [%.4f, %.4f], p=%.3g" % (r.handling, r.slope_per_doubling, r.ci_low, r.ci_high, r.p)
        for r in pooled.itertuples())]


def run(df, out):
    t = df[df["model"].str.lower().str.contains(TRANSFORMER_MODEL) & df["heads"].notna()]
    inits = sorted(t["emb_init_std"].dropna().unique())
    if not inits:
        raise Skip("no Transformer runs with emb_init_std")
    lines, reasons = [], []
    for ini in inits:
        sfx = "" if len(inits) == 1 else "_init%s" % ini
        try:
            part = _one(df[df["emb_init_std"] == ini], out, sfx)
        except Skip as e:  # one init without the needed runs must not hide the others
            reasons.append("init %s: %s" % (ini, e))
            continue
        lines += ["init %s:" % ini] + part if len(inits) > 1 else part
    if not lines:
        raise Skip("; ".join(reasons))
    if reasons:
        lines.append("Skipped " + "; ".join(reasons))
    return lines
