"""Part 9: tables for the article. Each change or difference has its p-value.

Tests (all two-sided):
- slope of one cell: bootstrap p-value over runs (dose_response.corruption_slope_table);
- comparison over datasets: Wilcoxon signed-rank test, paired by dataset, Holm correction
  inside each table; several groups at once: Friedman test;
- mixed model: z-test of a fixed-effect contrast (a group slope or a difference);
- attention heads: one-sample t-test over (dataset, seed) pairs; trend: t-test of the OLS slope;
- choice before training: Kendall tau test per dataset; methods: Wilcoxon over datasets;
- timing: Wilcoxon signed-rank test, paired by dataset and seed.
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import mixed as mx
from . import predict as pr
from .common import H_RANDOM, H_ZERO, TRANSFORMER_MODEL, Skip, mean_over_seeds, save_table
from .dose_response import corruption_slope_table
from .heads import PAIR
from .ranks import best_block, wilcoxon_holm

FAMILY = {"sparse": "Sparse", "scratch": "Word", "bpe": "BPE", "frozen": "Frozen",
          "pretrained": "Fine-tuned"}
HANDLING = {"zero": "Zero vectors", "subword_compose": "Subword composition",
            "random_rows": "Random rows", "unk_untrained": "Untrained UNK",
            "unk_trained": "Trained UNK"}
DATASETS = ["20ng", "r8", "r52", "ag_news", "mr", "polemo2_in", "ohsumed", "pubmed20k_rct",
            "medical_abstracts", "health_fact", "drug_reviews", "lex_ledgar", "lex_scotus",
            "abusive_clauses_pl", "fin_tweets_sentiment", "fin_tweets_topic",
            "arxiv_abstracts_single", "patent_abstracts", "so20", "so_quality", "cve_cwe",
            "devign_defect"]


def fmt_p(p):
    """p-value as printed in the article."""
    if p is None or not np.isfinite(p):
        return "n.a."
    if p < 0.001:
        return "<0.001"
    return "%.3f" % p if p < 0.1 else "%.2f" % p


def wilcoxon_p(d):
    """Two-sided Wilcoxon signed-rank test of differences d against zero."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d).pvalue)


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def _order(idx):
    return [d for d in DATASETS if d in idx] + sorted(d for d in idx if d not in DATASETS)


# ---------------------------------------------------------------- slopes
def slope_cells(df):
    c = corruption_slope_table(df)
    if c.empty:
        raise Skip("no slope cells")
    c["family"] = c.rep_family.map(FAMILY)
    return c


def family_values(cells):
    """Per dataset and family, slope on the rare-unit share. Sparse, Frozen and Fine-tuned have
    one cell per dataset; Word = median of its nine cells (handling x initial scale)."""
    u = cells[cells.x == "under5_rate"]
    v = u.groupby(["dataset", "family"]).slope.median().unstack()
    v = v[[f for f in ["Sparse", "Word", "Frozen", "Fine-tuned"] if f in v]]
    return v.loc[_order(v.index)]


def family_tests(cells):
    """Each family against zero, and each pair of families, over datasets."""
    out = {}
    for axis, fams in [("under5_rate", ["Sparse", "Word", "Frozen", "Fine-tuned"]),
                       ("fertility", ["BPE", "Frozen", "Fine-tuned"])]:
        u = cells[cells.x == axis]
        v = u.groupby(["dataset", "family"]).slope.median().unstack()
        v = v[[f for f in fams if f in v]].dropna()
        rows = []
        for f in v.columns:
            g = u[u.family == f]
            rows.append(dict(axis=axis, family=f, n_datasets=len(v), median=v[f].median(),
                             q25=v[f].quantile(0.25), q75=v[f].quantile(0.75),
                             n_cells=len(g), n_cells_sig=int(((g.p < 0.05) & (g.slope < 0)).sum()),
                             p_vs_zero=wilcoxon_p(v[f])))
        fam = pd.DataFrame(rows)
        pairs = []
        for a, b in itertools.combinations(v.columns, 2):
            d = v[a] - v[b]
            pairs.append(dict(axis=axis, a=a, b=b, n=len(d), median_diff=d.median(),
                              ratio_of_medians=v[a].median() / v[b].median(),
                              n_a_steeper=int((d < 0).sum()), p=wilcoxon_p(d)))
        pairs = pd.DataFrame(pairs, columns=["axis", "a", "b", "n", "median_diff", "ratio_of_medians",
                                             "n_a_steeper", "p"])
        pairs["p_holm"] = holm(pairs.p)
        fr = (stats.friedmanchisquare(*[v[c].values for c in v.columns])
              if v.shape[1] >= 3 and len(v) >= 2 else None)
        out[axis] = dict(families=fam, pairs=pairs, friedman=fr,
                         steepest=v.idxmin(axis=1).value_counts().to_dict(),
                         flattest=v.idxmax(axis=1).value_counts().to_dict())
    return out


def figure3_rows(cells):
    """Rows of the slope-by-family figure: family or word handling, both scales pooled.
    p: Wilcoxon over datasets of the per-dataset mean over the scale cells."""
    u = cells[cells.x == "under5_rate"].copy()
    u["group"] = np.where(u.rep_family == "scratch", "Word, " + u.handling.map(HANDLING), u.family)
    rows = []
    for gname, g in u.groupby("group"):
        per_ds = g.groupby("dataset").slope.mean()
        rows.append(dict(group=gname, n_cells=len(g), median=g.slope.median(),
                         q25=g.slope.quantile(0.25), q75=g.slope.quantile(0.75),
                         n_sig=int(((g.p < 0.05) & (g.slope < 0)).sum()),
                         p_vs_zero=wilcoxon_p(per_ds)))
    return pd.DataFrame(rows).sort_values("median")


def handling_tests(cells):
    """Word models: slope per handling and initial scale; p against zero vectors (Holm inside a
    scale); effect of the scale (1.0 minus 0.02) per handling (Holm over handlings)."""
    w = cells[(cells.x == "under5_rate") & (cells.rep_family == "scratch")].copy()
    w["h"] = w.handling.map(HANDLING)
    rows = []
    for s, g in w.groupby("emb_init_std"):
        piv = g.pivot_table(index="dataset", columns="h", values="slope")
        part = []
        for h in [x for x in HANDLING.values() if x in piv]:
            x = piv[h].dropna()
            r = dict(scale=s, handling=h, n=len(x), median=x.median(),
                     n_sig=int(((g.h == h) & (g.p < 0.05) & (g.slope < 0)).sum()),
                     p_vs_zero_raw=np.nan, n_steeper_than_zero=np.nan)
            if h != HANDLING[H_ZERO] and HANDLING[H_ZERO] in piv:
                d = (piv[h] - piv[HANDLING[H_ZERO]]).dropna()
                r.update(p_vs_zero_raw=wilcoxon_p(d), n_steeper_than_zero=int((d < 0).sum()),
                         median_diff_vs_zero=d.median())
            part.append(r)
        part = pd.DataFrame(part)
        part["p_vs_zero"] = holm(part.p_vs_zero_raw)
        rows.append(part)
    tab = pd.concat(rows, ignore_index=True)
    sc = w.pivot_table(index=["dataset", "h"], columns="emb_init_std", values="slope").dropna()
    srows = []
    for h, g in (sc.groupby(level="h") if {0.02, 1.0} <= set(sc.columns) else []):
        d = g[1.0] - g[0.02]
        srows.append(dict(handling=h, n=len(d), median_diff=d.median(),
                          n_steeper_at_1=int((d < 0).sum()), p=wilcoxon_p(d)))
    scale = pd.DataFrame(srows, columns=["handling", "n", "median_diff", "n_steeper_at_1", "p"])
    scale["p_holm"] = holm(scale.p)
    return tab, scale


def scale_effect_on_f1(df):
    """Word models, full training set, no cap: clean macro-F1 and the change at rho 0.2, by
    initial scale. p of 1.0 minus 0.02, paired by dataset, model and handling."""
    d = df[(df.rep_family == "scratch") & (df.train_frac == 1.0) & df.vocab_cap.isna()
           & df.handling.isin(["zero", "random_rows", "unk_untrained", "unk_trained"])]
    m = d.groupby(["dataset", "model", "handling", "heads", "emb_init_std", "corruption"],
                  dropna=False).macro_f1.mean().unstack("corruption")
    m = m.assign(clean=m[0.0], drop=m[0.2] - m[0.0])[["clean", "drop"]].reset_index()
    rows = []
    for h, g in m.groupby("handling"):
        p = g.pivot_table(index=["dataset", "model", "heads"], columns="emb_init_std",
                          values=["clean", "drop"], dropna=False)
        for meas in ["clean", "drop"]:
            if (meas, 0.02) not in p or (meas, 1.0) not in p:
                continue
            a, b = p[(meas, 0.02)], p[(meas, 1.0)]
            ok = a.notna() & b.notna()
            rows.append(dict(handling=HANDLING[h], measure=meas, mean_002=a[ok].mean(),
                             mean_1=b[ok].mean(), diff=(b - a)[ok].mean(), n=int(ok.sum()),
                             p=wilcoxon_p((b - a)[ok])))
    t = pd.DataFrame(rows, columns=["handling", "measure", "mean_002", "mean_1", "diff", "n", "p"])
    t["p_holm"] = np.nan
    for meas in ["clean", "drop"]:
        k = t.measure == meas
        t.loc[k, "p_holm"] = holm(t.loc[k, "p"])
    return t


# ---------------------------------------------------------------- mixed model
GROUPS = [("Sparse and BPE (no handling)", None),
          ("Frozen and fine-tuned (pretrained vocabulary)", "pretrained"),
          ("Word, zero vectors", "zero"), ("Word, subword composition", "subword_compose"),
          ("Word, random rows", "random_rows"), ("Word, untrained UNK", "unk_untrained"),
          ("Word, trained UNK", "unk_trained")]


def mixed_groups(df):
    """Refit the main mixed model (as in mixed.run) and give the slope on the rare-unit share
    per group, with its z-test, and the difference from the reference group."""
    ref = mx.reference_f1(df)
    m = mean_over_seeds(df).dropna(subset=["under5_rate", "macro_f1"])
    m = m[m.dataset.isin(ref.index)].copy()
    m["dF1"] = m["macro_f1"] - m["dataset"].map(ref)
    m["log_n"] = np.log(m["n_train_used"].clip(lower=1))
    m = m.reset_index(drop=True)
    x, _ = mx._design(m)
    res = mx._fit(m["dF1"], x, m["dataset"], True, m["under5_rate"])
    if res is None:
        raise Skip("mixed model did not converge")
    b = res.fe_params
    v = res.cov_params().loc[b.index, b.index]
    hnd = "C(handling, Treatment('none'))[T.%s]"
    rows = []
    for name, h in GROUPS:
        for kind in ["slope", "difference"]:
            if kind == "difference" and h is None:
                continue
            L = pd.Series(0.0, index=b.index)
            if kind == "slope":
                L["under5_rate"] = 1.0
            if h is not None:
                t = "under5_rate:" + hnd % h
                if t not in L.index:
                    continue
                L[t] = 1.0
            est = float(L @ b)
            se = float(np.sqrt(L @ v @ L))
            z = est / se
            rows.append(dict(group=name, kind=kind, estimate=est, se=se,
                             ci_low=est - 1.96 * se, ci_high=est + 1.96 * se,
                             p=float(2 * stats.norm.sf(abs(z)))))
    coef = pd.DataFrame(dict(term=b.index, coef=b.values, se=np.sqrt(np.diag(v)),
                             p=res.pvalues.loc[b.index].values))
    coef["ci_low"], coef["ci_high"] = coef.coef - 1.96 * coef.se, coef.coef + 1.96 * coef.se
    return pd.DataFrame(rows), coef, len(m), m.dataset.nunique()


# ---------------------------------------------------------------- heads
def heads_tests(df):
    """Gain of zero vectors over random rows (Transformer), per initial scale and head count."""
    t = df[df["model"].str.lower().str.contains(TRANSFORMER_MODEL) & df["heads"].notna()]
    rows, trend = [], []
    for ini, g0 in t.groupby("emb_init_std"):
        p = g0.pivot_table(index=PAIR, columns="handling", values="macro_f1")
        if H_RANDOM not in p or H_ZERO not in p:
            continue
        g = (p[H_ZERO] - p[H_RANDOM]).dropna().rename("gain").reset_index()
        s = g.groupby(["dataset", "heads", "seed"], as_index=False)["gain"].mean()
        for h, x in s.groupby("heads"):
            v = x.gain.values
            ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            rows.append(dict(scale=ini, heads=int(h), n=len(v), gain=v.mean(),
                             ci_low=v.mean() - ci, ci_high=v.mean() + ci,
                             p=float(stats.ttest_1samp(v, 0.0).pvalue)))
        r = stats.linregress(np.log2(s.heads), s.gain)
        hw = stats.t.ppf(0.975, len(s) - 2) * r.stderr
        trend.append(dict(scale=ini, slope_per_doubling=r.slope, ci_low=r.slope - hw,
                          ci_high=r.slope + hw, p=r.pvalue, n=len(s)))
    if not rows:
        raise Skip("no Transformer runs with zero and random rows")
    return pd.DataFrame(rows), pd.DataFrame(trend)


# ---------------------------------------------------------------- ranks
def rank_table(df):
    m = mean_over_seeds(df)
    m = m[(m.train_frac == 1.0) & (m.corruption == 0)]
    piv = best_block(m.pivot_table(index="dataset", columns="cfg", values="macro_f1"))
    fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    wt = wilcoxon_holm(piv)
    best = ranks.index[0]
    pb = {}
    for r in wt.itertuples():
        if r.cfg_a == best:
            pb[r.cfg_b] = r.p_holm
        elif r.cfg_b == best:
            pb[r.cfg_a] = r.p_holm
    tab = pd.DataFrame(dict(cfg=ranks.index, avg_rank=ranks.values,
                            mean_macro_f1=piv[ranks.index].mean().values,
                            p_holm_vs_best=[pb.get(c, np.nan) for c in ranks.index]))
    return tab, fr, piv.shape, int(wt["significant_0.05"].sum()), len(wt)


# ---------------------------------------------------------------- best macro-F1 per family
def best_f1(df):
    d = df[(df.train_frac == 1.0) & df.vocab_cap.isna() & (df.corruption == 0.0)].copy()
    d["family"] = d.rep_family.map(FAMILY)
    key = ["dataset", "family", "rep", "model", "handling", "heads", "emb_init_std", "bpe_vocab"]
    m = d.groupby(key, dropna=False).macro_f1.mean().reset_index()
    v = m.groupby(["dataset", "family"]).macro_f1.max().unstack()
    v = v[[f for f in ["Sparse", "Word", "BPE", "Frozen", "Fine-tuned"] if f in v]]
    v = v.loc[_order(v.index)]
    full = v.dropna()
    fr = (stats.friedmanchisquare(*[full[c].values for c in full.columns])
          if full.shape[1] >= 3 and len(full) >= 2 else None)
    rows = []
    if "Fine-tuned" in v:
        for f in [c for c in v.columns if c != "Fine-tuned"]:
            dd = (v[f] - v["Fine-tuned"]).dropna()
            rows.append(dict(family=f, mean_diff=dd.mean(), n_better=int((dd > 0).sum()),
                             p=wilcoxon_p(dd)))
    p = pd.DataFrame(rows, columns=["family", "mean_diff", "n_better", "p"])
    p["p_holm"] = holm(p.p)
    return v, p, fr, v.idxmax(axis=1).value_counts().to_dict()


# ---------------------------------------------------------------- choice before training
def prediction_tests(df):
    t = pr.loo(df)
    piv_tau = t.pivot_table(index="dataset", columns="method", values="tau")
    piv_reg = t.pivot_table(index="dataset", columns="method", values="regret")
    rows = []
    for meth in piv_tau.columns:
        r = dict(method=meth, mean_tau=piv_tau[meth].mean(), mean_regret=piv_reg[meth].mean(),
                 n_tau_sig=int(((t.method == meth) & (t.tau_p < 0.05) & (t.tau > 0)).sum()))
        if meth != "coverage_ridge":
            dt = piv_tau["coverage_ridge"] - piv_tau[meth]
            dr = piv_reg["coverage_ridge"] - piv_reg[meth]
            r.update(tau_cov_higher=int((dt > 0).sum()), p_tau=wilcoxon_p(dt),
                     regret_cov_lower=int((dr < 0).sum()), regret_cov_higher=int((dr > 0).sum()),
                     p_regret=wilcoxon_p(dr))
        rows.append(r)
    s = pd.DataFrame(rows)
    for c in ["p_tau", "p_regret"]:
        s[c + "_holm"] = holm(s[c])
    return t, s


# ---------------------------------------------------------------- timing
def timing_tests(results_dir):
    """Run 2 of the timing benchmark: medians per setup and paired tests against the best setup."""
    from .timing import load
    d = load(results_dir)
    d = d[d.run == d.run.max()].copy()
    s = d.groupby("setup").agg(macro_f1=("macro_f1", "mean"), train_s=("train_wall_s", "median"),
                               train_gpu_kJ=("train_gpu_energy_above_idle_J", "median"),
                               docs_per_s=("infer_docs_per_s", "median"),
                               latency_ms=("latency_ms_p50", "median"),
                               peak_vram_mb=("peak_vram_mb", "median"), n=("seed", "size"))
    s["train_gpu_kJ"] /= 1000.0
    s = s.sort_values("macro_f1", ascending=False)
    best = s.index[0]
    key = ["dataset", "seed"]
    b = d[d.setup == best].set_index(key)
    rows = []
    for setup in s.index[1:]:
        o = d[d.setup == setup].set_index(key)
        j = o.join(b, rsuffix="_best", how="inner")
        df1 = j.macro_f1 - j.macro_f1_best
        lr = np.log(j.train_wall_s / j.train_wall_s_best)
        rows.append(dict(setup=setup, n_pairs=len(j), dF1=df1.mean(), p_dF1=wilcoxon_p(df1),
                         time_ratio=float(np.exp(lr.median())), p_time=wilcoxon_p(lr)))
    p = pd.DataFrame(rows)
    p["p_dF1_holm"] = holm(p.p_dF1)
    p["p_time_holm"] = holm(p.p_time)
    return s.reset_index(), p, best


# ---------------------------------------------------------------- run
def run(df, out, results_dir=None):
    lines = []
    cells = slope_cells(df)
    save_table(cells, out, "article_slope_cells", "Within-run slope per cell with bootstrap p")
    fv = family_values(cells)
    save_table(fv.reset_index(), out, "article_family_slopes", "Slope per dataset and family")
    ft = family_tests(cells)
    for axis, r in ft.items():
        save_table(r["families"], out, "article_family_tests_%s" % axis, "Families against zero")
        save_table(r["pairs"], out, "article_family_pairs_%s" % axis, "Pairs of families")
        if r["friedman"] is not None:
            lines.append("Families on %s: Friedman chi2=%.2f, p=%.3g; steepest %s; flattest %s."
                         % (axis, r["friedman"].statistic, r["friedman"].pvalue,
                            r["steepest"], r["flattest"]))
    save_table(figure3_rows(cells), out, "article_figure3_rows", "Slope by family or handling")
    ht, sc = handling_tests(cells)
    save_table(ht, out, "article_handling_slopes", "Word handlings against zero vectors")
    save_table(sc, out, "article_handling_scale", "Initial scale 1.0 minus 0.02, slope")
    save_table(scale_effect_on_f1(df), out, "article_scale_f1", "Initial scale and macro-F1")
    mg, coef, n_obs, n_ds = mixed_groups(df)
    save_table(mg, out, "article_mixed_groups", "Mixed model: slope per group (n=%d, %d datasets)"
               % (n_obs, n_ds))
    save_table(coef, out, "article_mixed_coefficients", "Mixed model: fixed effects")
    hg, htr = heads_tests(df)
    save_table(hg, out, "article_heads_gain", "Zero vectors minus random rows per head count")
    save_table(htr, out, "article_heads_trend", "Gain change per doubling of heads")
    rk, fr, shape, n_sig, n_pairs = rank_table(df)
    save_table(rk, out, "article_ranks", "Mean ranks; Friedman chi2=%.2f, p=%.3g, %d datasets x %d"
               " setups; %d of %d pairs significant" % (fr.statistic, fr.pvalue, shape[0],
                                                       shape[1], n_sig, n_pairs))
    bf, bp, bfr, wins = best_f1(df)
    save_table(bf.reset_index(), out, "article_best_f1", "Best clean macro-F1 per family")
    fr_txt = "Friedman chi2=%.2f, p=%.3g" % (bfr.statistic, bfr.pvalue) if bfr is not None else "no Friedman test"
    save_table(bp, out, "article_best_f1_tests", "Families minus Fine-tuned; %s; best per dataset %s"
               % (fr_txt, wins))
    pt, ps = prediction_tests(df)
    save_table(pt, out, "article_predict_per_dataset", "Leave-one-dataset-out, with tau p-value")
    save_table(ps, out, "article_predict_tests", "Methods against coverage_ridge")
    lines.append("Tables with p-values written (article_*.csv).")
    if results_dir is not None:
        try:
            ts, tp, best = timing_tests(results_dir)
            save_table(ts, out, "article_timing", "Timing run 2: medians per setup")
            save_table(tp, out, "article_timing_tests", "Paired against %s" % best)
        except Skip as e:
            lines.append("Timing tables skipped: %s" % e)
    return lines


if __name__ == "__main__":
    import argparse
    from .common import load_results
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/")
    ap.add_argument("--out", default="analysis/out/")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frame, _ = load_results(a.results)
    frame = frame[frame["is_default_lr"]].reset_index(drop=True)
    print("\n".join(run(frame, a.out.rstrip("/"), a.results)))
