"""Part 1: dose-response of macro-F1 against under5_rate, random_mass and fertility.

BPE has no unseen units: a pseudo-word is cut into known pieces, so corruption does not move
under5_rate (median change 0.0002 at rho 0.2). For subword models the corruption shows as more
pieces per word, so fertility is their coverage axis: BPE runs are counted on fertility only.
Any other run is left out of a slope when its axis changes less than MIN_DX over the corruption
levels (a slope over a flat axis has no meaning)."""
import numpy as np
import pandas as pd

from .common import (Skip, ols_slope, plt, save_fig,
                     save_table, style)

MIN_ROWS = 8
MIN_DX = {"under5_rate": 0.005, "random_mass": 0.005, "fertility": 0.01}


def within_slope_boot(g, xname, n_boot=2000, seed=12345):
    """Slope of macro_f1 on x with config fixed effects (demeaning in config).

    CI: bootstrap over clusters (config x seed), 2000 resamples, fixed seed.
    """
    g = g.assign(_x=g[xname].astype(float), _y=g["macro_f1"].astype(float))
    g["_xy"], g["_xx"] = g._x * g._y, g._x ** 2
    cl = g.groupby(["cfg_full", "seed"]).agg(
        n=("_x", "size"), sx=("_x", "sum"), sy=("_y", "sum"),
        sxx=("_xx", "sum"), sxy=("_xy", "sum")).reset_index()
    cfg_id = pd.factorize(cl["cfg_full"])[0]
    m = np.eye(cfg_id.max() + 1)[cfg_id]            # clusters x configs
    s = cl[["n", "sx", "sy", "sxx", "sxy"]].values  # clusters x 5

    def slope(w):
        t = [(w * s[:, j]) @ m for j in range(5)]    # per config totals
        n_, sx, sy, sxx, sxy = t
        ok = n_ > 0
        num = np.where(ok, sxy - sx * sy / np.where(ok, n_, 1), 0.0).sum(-1)
        den = np.where(ok, sxx - sx ** 2 / np.where(ok, n_, 1), 0.0).sum(-1)
        return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1), np.nan)

    point = float(slope(np.ones(len(cl))))
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))
                  for _ in range(n_boot)]).astype(float)
    sl = slope(w)
    sl = sl[np.isfinite(sl)]
    if len(sl) < n_boot // 2 or not np.isfinite(point):
        return point, np.nan, np.nan, len(cl)
    return point, float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5)), len(cl)


def corruption_slope_table(df, n_boot=2000):
    """PRIMARY estimate. Inside one run (same trained model) regress macro_f1
    on coverage across the corruption levels. Mean over runs, bootstrap over runs.
    p = two-sided bootstrap p-value of the mean slope (same resamples as the interval).
    Data size cannot confound this, because the model is the same."""
    rows = []
    for xname in ["under5_rate", "random_mass", "fertility"]:
        if xname not in df:
            continue
        d = df.dropna(subset=[xname, "macro_f1"])
        if xname == "under5_rate":
            d = d[d.rep_family != "bpe"]  # BPE: the coverage axis is fertility
        rs = []
        for rid, g in d.groupby("run_key"):
            if g["corruption"].nunique() < 2 or g[xname].max() - g[xname].min() < MIN_DX[xname]:
                continue
            xc = g[xname] - g[xname].mean()
            s = float((xc * (g["macro_f1"] - g["macro_f1"].mean())).sum() / (xc ** 2).sum())
            r = g.iloc[0]
            rs.append(dict(dataset=r.dataset, rep_family=r.rep_family,
                           handling=r.handling, emb_init_std=r.emb_init_std, slope=s))
        rs = pd.DataFrame(rs)
        if rs.empty:
            continue
        rng = np.random.default_rng(12345)
        for (ds, fam, hd, ini), g in rs.groupby(
                ["dataset", "rep_family", "handling", "emb_init_std"], dropna=False):
            v = g["slope"].values
            lo = hi = p = np.nan
            if len(v) >= 3:
                bm = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
                lo, hi = np.percentile(bm, [2.5, 97.5])
                # Two-sided bootstrap p-value from the same resamples as the interval.
                p = min(1.0, 2.0 * min((bm >= 0).mean(), (bm <= 0).mean()))
            rows.append(dict(dataset=ds, rep_family=fam, handling=hd,
                             emb_init_std=ini, x=xname, n_runs=len(v),
                             slope=v.mean(), ci_low=lo, ci_high=hi, p=p))
    return pd.DataFrame(rows)


def partial_boot(g, xname, n_boot=2000, seed=12345):
    """Coefficient of x in: y ~ x + log(n_train_used) with config fixed effects.
    CI: bootstrap over clusters (config x seed)."""
    g = g.assign(_x=g[xname].astype(float), _z=np.log(g["n_train_used"].clip(lower=1)),
                 _y=g["macro_f1"].astype(float))
    v = {"n": None, "sx": g._x, "sz": g._z, "sy": g._y, "sxx": g._x ** 2,
         "sxz": g._x * g._z, "szz": g._z ** 2, "sxy": g._x * g._y, "szy": g._z * g._y}
    g = g.assign(_n=1.0, **{"_" + k: val for k, val in v.items() if k != "n"})
    names = ["n", "sx", "sz", "sy", "sxx", "sxz", "szz", "sxy", "szy"]
    cols = ["_n"] + ["_" + k for k in names[1:]]
    cl = g.groupby(["cfg_full", "seed"])[cols].sum().reset_index()
    cid = pd.factorize(cl["cfg_full"])[0]
    m = np.eye(cid.max() + 1)[cid]
    s = cl[cols].values

    def coef(w):
        n, sx, sz, sy, sxx, sxz, szz, sxy, szy = [(w * s[:, j]) @ m for j in range(9)]
        ok = n > 0
        n1 = np.where(ok, n, 1)
        a11 = np.where(ok, sxx - sx * sx / n1, 0).sum(-1)
        a12 = np.where(ok, sxz - sx * sz / n1, 0).sum(-1)
        a22 = np.where(ok, szz - sz * sz / n1, 0).sum(-1)
        b1 = np.where(ok, sxy - sx * sy / n1, 0).sum(-1)
        b2 = np.where(ok, szy - sz * sy / n1, 0).sum(-1)
        det = a11 * a22 - a12 ** 2
        good = np.abs(det) > 1e-12 * np.maximum(1e-12, np.abs(a11 * a22))
        return np.where(good, (a22 * b1 - a12 * b2) / np.where(good, det, 1), np.nan)

    point = float(coef(np.ones(len(cl))))
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))
                  for _ in range(n_boot)]).astype(float)
    b = coef(w)
    b = b[np.isfinite(b)]
    if len(b) < n_boot // 2 or not np.isfinite(point):
        return point, np.nan, np.nan, len(cl)
    return point, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(cl)


def partial_slope_table(df, n_boot=2000):
    """Slope over train fractions, with log(n_train_used) as covariate (rho = 0)."""
    rows = []
    d0 = df[df["corruption"] == 0]
    for xname in ["under5_rate", "random_mass"]:
        d = d0.dropna(subset=[xname, "macro_f1", "n_train_used"])
        for (ds, fam, hd, ini), g in d.groupby(
                ["dataset", "rep_family", "handling", "emb_init_std"], dropna=False):
            if g["train_frac"].nunique() < 3 or g[xname].std() < 1e-9:
                continue
            s, lo, hi, ncl = partial_boot(g, xname, n_boot)
            if np.isfinite(s):
                rows.append(dict(dataset=ds, rep_family=fam, handling=hd,
                                 emb_init_std=ini, x=xname, n=len(g),
                                 n_clusters=ncl, slope_partial=s, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def slope_table(df, n_boot=2000):
    rows = []
    for xname in ["under5_rate", "random_mass"]:
        d = df.dropna(subset=[xname, "macro_f1"])
        for (ds, fam, hd, ini), g in d.groupby(
                ["dataset", "rep_family", "handling", "emb_init_std"], dropna=False):
            if len(g) < MIN_ROWS or g[xname].std() < 1e-9:
                continue
            s, lo, hi, ncl = within_slope_boot(g, xname, n_boot)
            if not np.isfinite(s):
                continue
            rows.append(dict(dataset=ds, rep_family=fam, handling=hd, emb_init_std=ini, x=xname,
                             n=len(g), n_clusters=ncl, slope=s, ci_low=lo,
                             ci_high=hi,
                             slope_pooled=ols_slope(g[xname], g["macro_f1"])))
    return pd.DataFrame(rows)


def make_figure(df, tab, xname, out, name):
    inits = tab["emb_init_std"].unique()
    for ini in inits:
        t = tab[tab["emb_init_std"].isna() if pd.isna(ini) else tab["emb_init_std"] == ini]
        e = df[df["emb_init_std"].isna() if pd.isna(ini) else df["emb_init_std"] == ini]
        _figure(e, t, xname, out, name if len(inits) == 1 else "%s_init%s" % (name, ini))


def _figure(df, tab, xname, out, name):
    d = df.dropna(subset=[xname])
    sets = sorted(d["dataset"].unique())
    cells = sorted({(r.rep_family, r.handling)
                    for r in tab[tab.x == xname].itertuples()})
    if not sets or not cells:
        return
    nc = min(4, len(sets))
    nr = int(np.ceil(len(sets) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr),
                             squeeze=False, sharey=True)
    for k, ds in enumerate(sets):
        ax = axes[k // nc][k % nc]
        for i, (fam, hd) in enumerate(cells):
            g = d[(d.dataset == ds) & (d.rep_family == fam) & (d.handling == hd)]
            if len(g) < MIN_ROWS or g[xname].std() < 1e-9:
                continue
            b = np.polyfit(g[xname], g["macro_f1"], 1)
            xs = np.linspace(g[xname].min(), g[xname].max(), 20)
            st = style(i)
            ax.plot(xs, np.polyval(b, xs), color=st["color"],
                    linestyle=st["linestyle"], lw=1.2)
            ax.scatter(g[xname], g["macro_f1"], s=5, alpha=0.25,
                       color=st["color"], marker=st["marker"])
        ax.set_title(ds, fontsize=8)
        ax.set_xlabel(xname, fontsize=7)
        ax.tick_params(labelsize=7)
    for k in range(len(sets), nr * nc):
        axes[k // nc][k % nc].axis("off")
    for r in range(nr):
        axes[r][0].set_ylabel("macro-F1", fontsize=8)
    handles = []
    for i, (fam, hd) in enumerate(cells):
        st = style(i)
        handles.append(plt.Line2D([], [], color=st["color"], linestyle=st["linestyle"],
                                  marker=st["marker"], label="%s/%s" % (fam, hd)))
    fig.legend(handles=handles, loc="lower center", ncol=min(5, len(handles)),
               fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_fig(fig, out, name)


def _med(t, col="slope"):
    return t.groupby("rep_family")[col].median()


def run(df, out):
    if "under5_rate" not in df or df["under5_rate"].notna().sum() < MIN_ROWS:
        raise Skip("no under5_rate values")
    lines = []
    ct = corruption_slope_table(df)
    if len(ct):
        save_table(ct, out, "dose_response_corruption_only",
                   "PRIMARY: within-run slope over corruption levels (same trained "
                   "model). Mean over runs, 95 % bootstrap CI over runs")
        u = ct[ct.x == "under5_rate"]
        lines.append("PRIMARY (corruption-only, within run): %d cells on under5_rate, "
                     "%d with CI fully below 0. BPE runs are on the fertility axis; other runs whose "
                     "under5_rate moves less than %.3f are left out." % (len(u), (u.ci_high < 0).sum(), MIN_DX["under5_rate"]))
        for fam, v in _med(u).items():
            lines.append("  median corruption-only under5 slope, %s: %.3f" % (fam, v))
        f = ct[ct.x == "fertility"]
        if len(f):
            lines.append("Corruption-only slope on fertility (pieces per word, the coverage axis of "
                         "subword models): %d cells, %d with CI fully below 0."
                         % (len(f), (f.ci_high < 0).sum()))
            for fam, v in _med(f).items():
                lines.append("  median corruption-only fertility slope, %s: %.3f" % (fam, v))
        r = ct[(ct.x == "random_mass") & (ct.handling == "random_rows")]
        if len(r):
            lines.append("  median corruption-only random_mass slope, random_rows: %.3f"
                         % r.slope.median())
    else:
        lines.append("PRIMARY (corruption-only): skipped, no run has >= 2 corruption levels.")
    pt = partial_slope_table(df)
    if len(pt):
        save_table(pt, out, "dose_response_partial",
                   "Slope over train fractions with log(n_train_used) covariate "
                   "(config fixed effects, cluster bootstrap), rho = 0")
        u = pt[pt.x == "under5_rate"]
        lines.append("Partial slope over fractions (log n covariate): %d cells, "
                     "median %.3f, %d with CI fully below 0."
                     % (len(u), u.slope_partial.median(), (u.ci_high < 0).sum()))
    tab = slope_table(df)
    if tab.empty and not len(ct):
        raise Skip("no cell has enough rows for a slope")
    if len(tab):
        save_table(tab, out, "dose_response_slopes",
                   "Pooled slopes over all interventions (CONFOUNDED with training-set "
                   "size). Config fixed effects, cluster bootstrap over config x seed")
        make_figure(df, tab, "under5_rate", out, "fig_dose_response_under5")
        make_figure(df, tab, "random_mass", out, "fig_dose_response_random_mass")
        u = tab[tab.x == "under5_rate"]
        lines.append("Pooled slope over all interventions (CONFOUNDED with data size): "
                     "%d cells, %d negative, %d with CI fully below 0."
                     % (len(u), (u.slope < 0).sum(), (u.ci_high < 0).sum()))
        for fam, v in _med(u).items():
            lines.append("  median pooled (confounded) under5 slope, %s: %.3f" % (fam, v))
    return lines
