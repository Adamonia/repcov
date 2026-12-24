"""Robustness checks of the main results (effective robustness, confidence intervals, corpus groups, coverage,
deletion baseline, truncation, contrast definitions). Reuses common.py, factors.py, shift.py.

Usage: python3 -m analysis.review [--results DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit, logit

from . import factors
from . import shift as S
from .article_tables import fmt_p, holm, wilcoxon_p
from .common import load_results, to_markdown

DEF_RES = "results"
BASE_FAMS = ["sparse", "scratch", "bpe"]
MD: list[str] = []


def say(s=""):
    print(s)
    MD.append(s)


def table(df, title=None, note=None):
    if title:
        say("\n### " + title + "\n")
    if note:
        say(note + "\n")
    say(to_markdown(df, "%.4f"))


def pstr(p):
    return fmt_p(p)


def family_of(df):
    d = df.copy()
    d.loc[d.rep.astype(str).str.contains("4B"), "rep_family"] = "frozen_4b"
    return d


# ---------------------------------------------------------------- effective robustness
def er_runs(df, src, tgt, grp="dataset", fit_fams=BASE_FAMS):
    """Per run: x = F1 at level src, y = F1 at level tgt, ER = y - expit(a + b logit x), fit per grp on baseline runs."""
    s = df[df.corruption == src].set_index("run_key").macro_f1.rename("x")
    t = df[df.corruption == tgt].drop_duplicates("run_key").set_index("run_key")
    r = t.join(s, how="inner").rename(columns={"macro_f1": "y"}).reset_index()
    r["lx"] = logit(r.x.clip(0.001, 0.999))
    r["ly"] = logit(r.y.clip(0.001, 0.999))
    r["ER"] = np.nan
    fit = {}
    for g, sub in r.groupby(grp):
        b = sub[sub.rep_family.isin(fit_fams)]
        if len(b) < 3 or b.lx.std() < 1e-9:
            continue
        slope, icpt = np.polyfit(b.lx, b.ly, 1)
        fit[g] = (icpt, slope, len(b))
        m = r[grp] == g
        r.loc[m, "ER"] = r.loc[m, "y"] - expit(icpt + slope * r.loc[m, "lx"])
    return r, fit


def er_frame(r):
    """Frame in factors format: ER at level 0.2, zero at level 0.0, so 'robust' = ER(B) - ER(A)."""
    r = r.dropna(subset=["ER"])
    a = r.assign(macro_f1=r.ER, corruption=0.2)
    b = r.assign(macro_f1=0.0, corruption=0.0)
    return pd.concat([a, b], ignore_index=True)


def effects(frame, pair=False):
    """17 contrasts: mean effect (robust), Wilcoxon p over units (datasets or pairs), n."""
    d = factors._prep(frame)
    rows = []
    for label, a, b, f in factors.items():
        x = factors.diffs(d, a, b, f)
        if len(x) and pair:
            x = x.assign(dataset=x.dataset.map(S.pair_of))
        s = factors.summarise(x)
        rows.append({"contrast": label, "effect": s.get("robust", np.nan), "p": s.get("robust_p", np.nan),
                     "n": s.get("robust_n", np.nan)})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.values)
    return t


def boot_spearman(x, y, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        out.append(stats.spearmanr(x[i], y[i]).statistic)
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975)), len(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEF_RES)
    ap.add_argument("--out", default="analysis/out_review")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")

    grid, _ = load_results(a.results)
    sh, _ = load_results(str(Path(a.results) / "runs_shift.jsonl"))
    grid1 = grid[grid.train_frac == 1.0]

    # ---- reproduction check
    say("# Review analyses\n")
    say("## 0. Reproduction check\n")
    t4 = factors.contrast_table(grid)
    ce, _pp = S.contrast_effects(sh)
    m = ce[["contrast", "robust", "robust_p_holm", "robust_n"]].merge(
        t4[["contrast", "robust"]], on="contrast", suffixes=("_shift", "_pseudo"))
    rho0, p0 = S.perm_spearman(m.robust_pseudo, m.robust_shift)
    h = ce.set_index("contrast")
    c_ft = "Pretrained encoder (fine-tuned) vs Transformer from scratch"
    c_bpe = "BPE vocabulary 1,000 vs 8,000"
    say(f"- Primary test: Spearman rho = {rho0:.3f}, one-sided permutation p = {p0:.3f} (paper 0.23 / 0.19).")
    for c in (c_ft, c_bpe):
        say(f"- {c}: shift effect {h.loc[c, 'robust']:+.3f}, Holm p = {h.loc[c, 'robust_p_holm']:.4f} (paper +0.056/+0.019, 0.004).")
    ok = (abs(rho0 - 0.23) < 0.01 and abs(p0 - 0.19) < 0.01 and h.loc[c_ft, "robust_p_holm"] < 0.005
          and h.loc[c_bpe, "robust_p_holm"] < 0.005 and abs(h.loc[c_ft, "robust"] - 0.056) < 0.001
          and abs(h.loc[c_bpe, "robust"] - 0.019) < 0.001)
    say(f"- Reproduction check: {'PASSED' if ok else 'FAILED'}")
    if not ok:
        (out / "review.md").write_text("\n".join(MD), encoding="utf-8")
        print("Reproduction failed; stopping.")
        return 1

    # ---- 1. effective robustness under shift
    say("\n## 1. Effective robustness (ER)\n")
    shc = family_of(sh)
    rs, fit_s = er_runs(shc, S.IN_DOMAIN, S.TARGET)
    rs["pair"] = rs.dataset.map(S.pair_of)
    fit_df = pd.DataFrame([{"dataset": k, "a": v[0], "b": v[1], "n_fit": v[2]} for k, v in fit_s.items()])
    fit_df.to_csv(out / "er_shift_fit.csv", index=False)
    say(f"Shift fits: {len(fit_df)} directed shifts, slope b mean {fit_df.b.mean():.3f} (range {fit_df.b.min():.3f} to {fit_df.b.max():.3f}), "
        f"runs per fit {fit_df.n_fit.min()}-{fit_df.n_fit.max()}.")
    rs["loss"] = rs.x - rs.y
    rs["rel_loss"] = rs.loss / rs.x
    # run -> family per directed shift -> mean over directions -> pairs
    fd = rs.groupby(["dataset", "pair", "rep_family"])[["ER", "loss", "rel_loss"]].mean().reset_index()
    fp = fd.groupby(["pair", "rep_family"])[["ER", "loss", "rel_loss"]].mean().reset_index()
    fp.to_csv(out / "er_family_by_pair.csv", index=False)
    pv = fp.pivot(index="pair", columns="rep_family", values="ER")
    fams = [f for f in ["sparse", "scratch", "bpe", "pretrained", "frozen", "frozen_4b"] if f in pv]
    rows = []
    for f in fams:
        row = {"family": f, "n_pairs": int(pv[f].notna().sum()), "mean_ER": pv[f].mean(),
               "loss": fp[fp.rep_family == f].loss.mean(), "rel_loss": fp[fp.rep_family == f].rel_loss.mean()}
        rows.append(row)
    fam_t = pd.DataFrame(rows)
    for ref in ("scratch", "sparse"):
        diffs_, ps, ns = [], [], []
        for f in fams:
            if f == ref:
                diffs_.append(np.nan); ps.append(np.nan); ns.append(0)
                continue
            d = (pv[f] - pv[ref]).dropna()
            diffs_.append(d.mean()); ps.append(wilcoxon_p(d.values)); ns.append(len(d))
        ps = np.array(ps, float)
        ph = np.full(len(ps), np.nan)
        ok_ = np.isfinite(ps)
        ph[ok_] = holm(ps[ok_])
        fam_t[f"d_vs_{ref}"] = diffs_
        fam_t[f"p_vs_{ref}"] = [pstr(p) for p in ps]
        fam_t[f"holm_vs_{ref}"] = [pstr(p) for p in ph]
        fam_t[f"n_vs_{ref}"] = ns
    fam_t.to_csv(out / "er_family.csv", index=False)
    table(fam_t, "1a. Family ER under shift (mean over pairs; diffs vs reference with Wilcoxon p over pairs and Holm over families)")

    esh = effects(er_frame(rs), pair=True)
    esh.to_csv(out / "er_shift_contrasts.csv", index=False)
    table(esh.assign(p=esh.p.map(pstr), p_holm=esh.p_holm.map(pstr)),
          "1b. Contrast effects on ER under shift (B minus A; Wilcoxon over pairs; Holm over 17)")

    rg, fit_g = er_runs(grid1, 0.0, 0.2)
    fg = pd.DataFrame([{"dataset": k, "a": v[0], "b": v[1], "n_fit": v[2]} for k, v in fit_g.items()])
    fg.to_csv(out / "er_grid_fit.csv", index=False)
    say(f"\nGrid fits: {len(fg)} datasets, slope b mean {fg.b.mean():.3f} (range {fg.b.min():.3f} to {fg.b.max():.3f}).")
    egr = effects(er_frame(rg), pair=False)
    egr.to_csv(out / "er_grid_contrasts.csv", index=False)
    table(egr.assign(p=egr.p.map(pstr), p_holm=egr.p_holm.map(pstr)),
          "1c. Contrast effects on ER to unseen words in the grid, rho 0.2 (paired by dataset; Holm over 17)")

    mm = egr[["contrast", "effect"]].merge(esh[["contrast", "effect"]], on="contrast", suffixes=("_grid", "_shift")).dropna()
    rho_er, p_er = S.perm_spearman(mm.effect_grid, mm.effect_shift)
    say(f"\n### 1d. Primary test with ER effects\n\nSpearman rho = {rho_er:.3f} (n = {len(mm)}), one-sided permutation p = {p_er:.3f} (10,000 permutations). "
        f"Same sign: {int((np.sign(mm.effect_grid) == np.sign(mm.effect_shift)).sum())} of {len(mm)}.\n")

    # ---- 2. CI of rho
    say("## 2. Uncertainty of the primary rho\n")
    n = len(m)
    z = np.arctanh(rho0)
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    blo, bhi, nb = boot_spearman(m.robust_pseudo.values, m.robust_shift.values)
    zpow = stats.norm.ppf(0.95) + stats.norm.ppf(0.80)
    rmin = float(np.tanh(zpow / np.sqrt(n - 3)))
    ci = pd.DataFrame([{"rho": rho0, "n": n, "fisher_lo": lo, "fisher_hi": hi, "boot_lo": blo, "boot_hi": bhi,
                        "boot_valid": nb, "min_detectable_rho_80pct_one_sided_0.05": rmin}])
    ci.to_csv(out / "rho_ci.csv", index=False)
    table(ci)

    # ---- 3. corpus dependence
    say("## 3. Corpus dependence (mixed model)\n")
    pairs = sorted(sh.dataset.map(S.pair_of).unique())

    def grp(p):
        if p.startswith("amazon"):
            return "amazon"
        if p.startswith("ng_"):
            return "newsgroups"
        if p in ("reviews_pl", "reviews_pl_shop"):
            return "polish_reviews"
        return p
    gmap = pd.DataFrame({"pair": pairs, "group": [grp(p) for p in pairs]})
    gmap["n_directed"] = [int(sh[sh.dataset.map(S.pair_of) == p].dataset.nunique()) for p in pairs]
    table(gmap, "Pair to group mapping")
    d = factors._prep(S.as_factor_levels(sh))
    rows = []
    for label, a_, b_, f in factors.items():
        x = factors.diffs(d, a_, b_, f)
        per = x.groupby(["dataset", "corruption"])["diff"].mean().unstack("corruption")
        eff = (per[0.2] - per[0.0]).dropna().rename("y").reset_index()
        eff["group"] = eff.dataset.map(lambda s: grp(S.pair_of(s)))
        r = {"contrast": label, "n_directed": len(eff)}
        try:
            fit = smf.mixedlm("y ~ 1", eff, groups=eff["group"]).fit(reml=True)
            ci_ = fit.conf_int().loc["Intercept"]
            r.update(estimate=fit.params["Intercept"], lo=ci_[0], hi=ci_[1], p=fit.pvalues["Intercept"],
                     group_var=float(fit.cov_re.iloc[0, 0]))
        except Exception as e:  # noqa: BLE001
            r.update(estimate=np.nan, lo=np.nan, hi=np.nan, p=np.nan, group_var=np.nan, err=str(e)[:40])
        rows.append(r)
    mx = pd.DataFrame(rows)
    mx["p_holm"] = holm(mx.p.values)
    cmp_ = ce[["contrast", "robust", "robust_p", "robust_p_holm"]].rename(
        columns={"robust": "pair_mean", "robust_p": "wilcoxon_p", "robust_p_holm": "wilcoxon_holm"})
    mx = mx.merge(cmp_, on="contrast")
    mx.to_csv(out / "mixed_corpus.csv", index=False)
    table(mx.assign(p=mx.p.map(pstr), p_holm=mx.p_holm.map(pstr), wilcoxon_p=mx.wilcoxon_p.map(pstr),
                    wilcoxon_holm=mx.wilcoxon_holm.map(pstr)),
          "MixedLM (random intercept per corpus group) vs per-pair Wilcoxon")

    # ---- 4. coverage
    say("## 4. Coverage under shift vs under corruption\n")
    metrics = ["oov_rate", "under5_rate", "fertility"]
    sw = shc[shc.corruption.isin([S.IN_DOMAIN, S.TARGET])]
    ds = sw.pivot_table(index=["dataset", "rep_family", "run_key"], columns="corruption", values=metrics + ["macro_f1"])
    dl = pd.DataFrame({f"d_{k}": ds[(k, S.TARGET)] - ds[(k, S.IN_DOMAIN)] for k in metrics})
    dl["loss"] = ds[("macro_f1", S.IN_DOMAIN)] - ds[("macro_f1", S.TARGET)]
    dsh = dl.groupby(["dataset", "rep_family"]).mean().reset_index()
    dsh.to_csv(out / "coverage_shift_by_directed_shift.csv", index=False)
    g1 = family_of(grid1)
    gp = g1[g1.corruption.isin([0.0, 0.2])].pivot_table(index=["dataset", "rep_family", "run_key"], columns="corruption",
                                                        values=metrics + ["macro_f1"])
    dg = pd.DataFrame({f"d_{k}": gp[(k, 0.2)] - gp[(k, 0.0)] for k in metrics})
    dg["loss"] = gp[("macro_f1", 0.0)] - gp[("macro_f1", 0.2)]
    dgr = dg.groupby(["dataset", "rep_family"]).mean().reset_index()
    dgr.to_csv(out / "coverage_grid_by_dataset.csv", index=False)
    a1 = dsh.groupby("rep_family")[[f"d_{k}" for k in metrics] + ["loss"]].mean().add_prefix("shift_")
    a2 = dgr.groupby("rep_family")[[f"d_{k}" for k in metrics] + ["loss"]].mean().add_prefix("corr02_")
    side = a1.join(a2, how="outer").reset_index()
    side = side[["rep_family"] + [f"{p}_{c}" for c in ["d_oov_rate", "d_under5_rate", "d_fertility", "loss"] for p in ("shift", "corr02")]]
    side.to_csv(out / "coverage_side_by_side.csv", index=False)
    table(side, "Mean change source -> target (shift, 24 directed shifts) vs rho 0 -> 0.2 (grid, 22 datasets)")
    rows = []
    for f, sub in dsh.groupby("rep_family"):
        sub = sub.dropna(subset=["d_under5_rate", "loss"])
        if len(sub) >= 5 and sub.d_under5_rate.std() > 0:
            r = stats.spearmanr(sub.loss, sub.d_under5_rate)
            rows.append({"family": f, "n_shifts": len(sub), "rho": r.statistic, "p": r.pvalue})
    sp = pd.DataFrame(rows)
    sp.to_csv(out / "coverage_spearman.csv", index=False)
    table(sp.assign(p=sp.p.map(pstr)), "Spearman: loss under shift vs change in under5_rate (per family, over directed shifts)")

    # ---- 5. deletion baseline
    say("## 5. Deletion baseline\n")
    mk = pd.read_json(Path(a.results) / "masking.jsonl", lines=True)
    mk = mk[mk.status.fillna("ok") == "ok"]
    w = mk[mk.condition.isin(["clean|none", "pseudo|none", "real|none", "delete|none"])].pivot_table(
        index=["source_run_key", "dataset", "family"], columns="condition", values="macro_f1").dropna().reset_index()
    w["loss_pseudo"] = w["clean|none"] - w["pseudo|none"]
    w["loss_real"] = w["clean|none"] - w["real|none"]
    w["loss_delete"] = w["clean|none"] - w["delete|none"]
    w["inj_pseudo"] = w.loss_pseudo - w.loss_delete
    w["inj_real"] = w.loss_real - w.loss_delete
    qs = ["loss_pseudo", "loss_real", "loss_delete", "inj_pseudo", "inj_real"]
    dd = w.groupby(["family", "dataset"])[qs].mean().reset_index()
    rows = []
    for f, sub in dd.groupby("family"):
        r = {"family": f, "n_runs": int((w.family == f).sum()), "n_datasets": len(sub)}
        for q in qs:
            r[q] = sub[q].mean()
            r["p_" + q] = wilcoxon_p(sub[q].values) if len(sub) >= 2 else np.nan
        rows.append(r)
    dl_ = pd.DataFrame(rows)
    for q in qs:
        dl_["holm_" + q] = holm(dl_["p_" + q].values)
    dl_.to_csv(out / "deletion_baseline.csv", index=False)
    show = dl_[["family", "n_runs", "n_datasets"] + qs].copy()
    for q in ("inj_pseudo", "inj_real"):
        show["p_" + q] = dl_["p_" + q].map(pstr)
        show["holm_" + q] = dl_["holm_" + q].map(pstr)
    table(show, "Mean loss (clean minus condition) and injection cost vs deletion",
          "Wilcoxon over datasets (runs averaged within dataset), Holm over families. Small n limits the minimum attainable p.")

    # ---- 6. truncation
    say("## 6. Truncation check (grid, train_frac 1.0)\n")
    rows = []
    gt = grid1[grid1.rep_family.isin(["bpe", "pretrained", "frozen"]) & grid1.corruption.isin([0.0, 0.2])]
    tp = gt.pivot_table(index=["dataset", "rep_family", "run_key"], columns="corruption",
                        values=["fertility", "trunc_rate", "macro_f1"]).dropna()
    T = pd.DataFrame({"dfert": tp[("fertility", 0.2)] - tp[("fertility", 0.0)],
                      "dtrunc": tp[("trunc_rate", 0.2)] - tp[("trunc_rate", 0.0)],
                      "trunc02": tp[("trunc_rate", 0.2)],
                      "loss": tp[("macro_f1", 0.0)] - tp[("macro_f1", 0.2)]}).reset_index()
    T.to_csv(out / "truncation_runs.csv", index=False)

    def ols(sub, cols):
        X = sm.add_constant(sub[cols])
        f = sm.OLS(sub["loss"], X).fit()
        c = sm.OLS(sub["loss"], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.dataset)[0]})
        return f, c
    for fam, sub in T.groupby("rep_family"):
        f, c = ols(sub, ["dfert", "dtrunc"])
        rows.append({"family": fam, "model": "loss ~ dfert + dtrunc", "n_runs": len(sub), "n_datasets": sub.dataset.nunique(),
                     "b_dfert": f.params["dfert"], "p_ols": pstr(f.pvalues["dfert"]), "p_cl": pstr(c.pvalues["dfert"]),
                     "b_dtrunc": f.params["dtrunc"], "p_ols2": pstr(f.pvalues["dtrunc"]), "p_cl2": pstr(c.pvalues["dtrunc"]),
                     "mean_dfert": sub.dfert.mean(), "mean_dtrunc": sub.dtrunc.mean()})
        dm = sub.groupby("dataset").trunc02.mean()
        low = dm[dm < 0.05].index
        s2 = sub[sub.dataset.isin(low)]
        if len(s2) > 5 and s2.dfert.std() > 0:
            f, c = ols(s2, ["dfert"])
            rows.append({"family": fam, "model": "loss ~ dfert, datasets with trunc<0.05", "n_runs": len(s2),
                         "n_datasets": len(low), "b_dfert": f.params["dfert"], "p_ols": pstr(f.pvalues["dfert"]),
                         "p_cl": pstr(c.pvalues["dfert"]), "mean_dfert": s2.dfert.mean(), "mean_dtrunc": s2.dtrunc.mean()})
    tr = pd.DataFrame(rows)
    tr.to_csv(out / "truncation.csv", index=False)
    table(tr, "OLS of loss (F1 at rho 0 minus F1 at rho 0.2) on changes in fertility and truncation rate",
          "p_ols: plain OLS; p_cl: cluster-robust by dataset (p_ols2/p_cl2 for dtrunc).")

    # ---- 7. contrast definitions
    say("## 7. Contrast definitions\n")
    fmt = lambda s: ", ".join(f"{k}={v}" for k, v in s.items())  # noqa: E731
    cd = []
    for label, a_, b_, f in factors.items():
        cd.append({"contrast": label, "A": fmt(a_), "B": fmt(b_), "matched_on": f or "-"})
    cd = pd.DataFrame(cd)
    cd["n_datasets_grid"] = t4.robust_n.values
    cd["n_pairs_shift"] = ce.robust_n.values
    cd.to_csv(out / "contrast_definitions.csv", index=False)
    table(cd, "Setups A and B (filters; unspecified columns are free and averaged). 'nan' = column empty. Matched = pairs agree on all other design columns.")

    d0 = factors._prep(grid)
    d0 = d0[d0.corruption == 0.0]
    ds_mean = lambda sel: sel.groupby("dataset").macro_f1.mean()  # noqa: E731
    rob = ds_mean(d0[(d0.rep == "FacebookAI/roberta-base") & (d0.model == "finetune")])
    W = d0[(d0.rep_family == "scratch") & (d0.rep == "word") & (d0.vocab_cap == "nan")]
    setups = {
        "BPE 8k Transformer (h4)": d0[(d0.rep_family == "bpe") & (d0.model == "transformer") & (d0.bpe_vocab == "8000.0")],
        "word Transformer zero std1.0 h4": W[(W.model == "transformer") & (W.handling == "zero") & (W.emb_init_std == "1.0") & (W.heads == "4.0")],
        "word Transformer zero std0.02 h4": W[(W.model == "transformer") & (W.handling == "zero") & (W.emb_init_std == "0.02") & (W.heads == "4.0")],
        "word Transformer zero std1.0 all heads": W[(W.model == "transformer") & (W.handling == "zero") & (W.emb_init_std == "1.0")],
        "word Transformer zero std0.02 all heads": W[(W.model == "transformer") & (W.handling == "zero") & (W.emb_init_std == "0.02")],
        "word Transformer zero, all std/heads": W[(W.model == "transformer") & (W.handling == "zero")],
        "word pool zero std1.0": W[(W.model == "pool") & (W.handling == "zero") & (W.emb_init_std == "1.0")],
        "word pool zero std0.02": W[(W.model == "pool") & (W.handling == "zero") & (W.emb_init_std == "0.02")],
        "word pool zero, both std": W[(W.model == "pool") & (W.handling == "zero")],
        "contrast-A pool (all handlings, both std)": W[W.model == "pool"],
        "contrast-B Transformer h4 (all handlings, both std)": W[(W.model == "transformer") & (W.heads == "4.0")],
    }
    rows = []
    for k, sel in setups.items():
        mm_ = ds_mean(sel)
        com = mm_.index.intersection(rob.index)
        rows.append({"setup": k, "n_ds_all": len(mm_), "mean_F1_all_ds": mm_.mean(), "n_ds_roberta": len(com),
                     "mean_minus_roberta": (mm_[com] - rob[com]).mean(),
                     "mean_F1_on_common_with_bpe8k": np.nan})
    su = pd.DataFrame(rows)
    ref = ds_mean(setups["BPE 8k Transformer (h4)"])
    for i, (k, sel) in enumerate(setups.items()):
        mm_ = ds_mean(sel)
        com = mm_.index.intersection(ref.index)
        su.loc[i, "mean_F1_on_common_with_bpe8k"] = mm_[com].mean()
    su = su.rename(columns={"mean_F1_on_common_with_bpe8k": "mean_F1_same_ds_as_bpe"})
    su.to_csv(out / "setups_vs_roberta.csv", index=False)
    table(su, "Whole setups, clean macro-F1 (train_frac 1.0, mean over seeds then datasets); gap from fine-tuned RoBERTa-base on datasets where RoBERTa exists")

    def cdiff(a_, b_):
        x = factors.diffs(factors._prep(grid), a_, b_, None)
        x = x[x.corruption == 0.0]["diff"]
        return x.mean(), len(x)
    itm = {l: (a_, b_, f) for l, a_, b_, f in factors.items()}
    rows = []
    for label in ("BPE (8,000) vs words, Transformer", "Transformer vs pooling (words)"):
        a_, b_, f = itm[label]
        v, n_ = cdiff(a_, b_)
        rows.append({"quantity": f"Contrast '{label}' clean diff (B-A)", "value": v, "n_ds": n_})
    wt = lambda k: ds_mean(setups[k])  # noqa: E731
    pairs_ = [("BPE 8k Tr (h4) - word Tr zero std1.0 h4", "BPE 8k Transformer (h4)", "word Transformer zero std1.0 h4"),
              ("BPE 8k Tr (h4) - word Tr zero std0.02 h4", "BPE 8k Transformer (h4)", "word Transformer zero std0.02 h4"),
              ("word Tr zero std1.0 h4 - word pool zero std1.0", "word Transformer zero std1.0 h4", "word pool zero std1.0"),
              ("word Tr zero std0.02 h4 - word pool zero std0.02", "word Transformer zero std0.02 h4", "word pool zero std0.02"),
              ("word Tr zero (all std/heads) - word pool zero (both std)", "word Transformer zero, all std/heads", "word pool zero, both std"),
              ("contrast-B Tr h4 (all handl/std) - contrast-A pool (all handl/std)", "contrast-B Transformer h4 (all handlings, both std)", "contrast-A pool (all handlings, both std)")]
    for lab, k1, k2 in pairs_:
        x = wt(k1) - wt(k2)
        rows.append({"quantity": lab, "value": x.dropna().mean(), "n_ds": int(x.notna().sum())})
    # matched by handling and std
    pm = W[(W.model == "pool")].groupby(["dataset", "handling", "emb_init_std"]).macro_f1.mean()
    tm = W[(W.model == "transformer") & (W.heads == "4.0")].groupby(["dataset", "handling", "emb_init_std"]).macro_f1.mean()
    x = (tm - pm).dropna()
    rows.append({"quantity": "Tr h4 - pool matched on handling and std (all cells)", "value": x.mean(), "n_ds": x.reset_index().dataset.nunique()})
    for hnd in ("zero",):
        xx = x.xs(hnd, level="handling")
        for sd, v in xx.groupby(level="emb_init_std").mean().items():
            rows.append({"quantity": f"Tr h4 - pool, {hnd}, std {sd}", "value": v, "n_ds": xx.xs(sd, level="emb_init_std").shape[0]})
    cmpt = pd.DataFrame(rows)
    cmpt.to_csv(out / "inconsistency_check.csv", index=False)
    table(cmpt, "Contrast pairing vs specific setups (clean macro-F1 differences, mean over datasets)")

    (out / "review.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    print("written", out / "review.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
