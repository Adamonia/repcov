"""Stage D and the review round (PROTOCOL items 17 and 18): the tests fixed in advance.

Item 17: four tests on the step-74 runs (13 pairs of stages B and C, and the 22 datasets), Holm over four.
Item 18: (i) setup-level correlation on the 8 stage D pairs; (ii) replication family on the 8 pairs, Holm
over four; (iii) equivalence (TOST, margin 0.01) on all 21 pairs, Holm over 11; (iv) the primary test of
item 16 on stage D and on all 21 pairs, the 17 contrasts with Holm over 17, and a mixed model as a check.
Output: analysis/out_stage_d/stage_d.md and CSV files.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from . import factors
from . import quality3d as Q
from . import shift as S
from .article_tables import holm
from .common import load_results
from .review import er_frame, er_runs

warnings.filterwarnings("ignore")
ALPHA, MARGIN = 0.05, 0.01
BASE = ["sparse", "scratch", "bpe"]
OUT: list[str] = []


def say(s=""):
    print(s)
    OUT.append(s)


def p_str(p):
    return "n/a" if p is None or not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def wil(x, alt):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.all(x == 0):
        return np.nan
    return float(stats.wilcoxon(x, alternative=alt, zero_method="wilcox").pvalue)


def jl(path):
    d, _ = load_results(path)
    return d


def modern_name(rep: str) -> str:
    r = str(rep)
    if r.startswith("random:"):
        return "Encoder from random weights"
    if "ModernBERT" in r:
        return "ModernBERT-base"
    if "deberta" in r.lower():
        return "DeBERTa-v3-base (mDeBERTa for Polish)"
    if "Qwen3-0.6B" in r:
        return "Qwen3-0.6B fine-tuned"
    return r


def setup_scores(grid: pd.DataFrame, shift: pd.DataFrame) -> pd.DataFrame:
    """Per setup: loss to unseen words (grid, rho 0 minus 0.2, mean over datasets) and loss under shift
    (in-domain minus target, mean over directions, then over pairs). Modern encoders named by model."""
    def name(d):
        d = d.copy()
        new = d.rep.astype(str).str.startswith("random:") | (
            (d.rep_family == "pretrained") & ~d.rep.isin(Q.GENERAL))
        d = d[~d.rep.astype(str).str.contains("Embedding-4B")]
        new = new.loc[d.index]
        d["setup"] = [modern_name(r.rep) if n else Q.setup_name(r) for r, n in zip(d.itertuples(), new)]
        return d
    g = name(grid[pd.to_numeric(grid.train_frac) == 1.0])
    g["corruption"] = pd.to_numeric(g.corruption)
    per = g.groupby(["setup", "dataset", "corruption"]).macro_f1.mean().unstack("corruption").dropna(subset=[0.0, 0.2])
    unseen = (per[0.0] - per[0.2]).groupby("setup").mean().rename("loss_unseen")
    s = name(shift)
    s["corruption"] = pd.to_numeric(s.corruption)
    sp = s.groupby(["setup", "dataset", "corruption"]).macro_f1.mean().unstack("corruption").dropna()
    sp["loss"] = sp[-1.0] - sp[0.0]
    sp = sp.reset_index()
    sp["pair"] = sp.dataset.map(S.pair_of)
    ls = sp.groupby(["setup", "pair"]).loss.mean().groupby("setup").mean().rename("loss_shift")
    return pd.concat([unseen, ls], axis=1).dropna()


def er_setup(grid, shift):
    """Effective robustness per setup: grid (rho 0.2 on clean, per dataset) and shift (target on source)."""
    def name(d):
        d = d.copy()
        d["setup"] = [modern_name(r.rep) if (str(r.rep).startswith("random:") or
                      (r.rep_family == "pretrained" and r.rep not in Q.GENERAL)) else Q.setup_name(r)
                      for r in d.itertuples()]
        return d
    g = grid[pd.to_numeric(grid.train_frac) == 1.0]
    g = g[~g.rep.astype(str).str.contains("Embedding-4B")]
    rg, _ = er_runs(g[g.corruption.isin([0.0, 0.2])], 0.0, 0.2, "dataset", BASE)
    rg = name(rg.dropna(subset=["ER"]))
    eg = rg.groupby(["setup", "dataset"]).ER.mean().groupby("setup").mean().rename("er_unseen")
    s = shift[~shift.rep.astype(str).str.contains("Embedding-4B")]
    rs, _ = er_runs(s, -1.0, 0.0, "dataset", BASE)
    rs = name(rs.dropna(subset=["ER"]))
    rs["pair"] = rs.dataset.map(S.pair_of)
    es = rs.groupby(["setup", "pair"]).ER.mean().groupby("setup").mean().rename("er_shift")
    return pd.concat([eg, es], axis=1).dropna()


def boot_ci(x, y, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) and np.ptp(y[i]):
            v.append(stats.spearmanr(x[i], y[i]).statistic)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def per_pair_contrast(shift, label, er=False):
    """Per pair: effect of one item-15 contrast (positive = B loses less, or has higher ER)."""
    frame = S.as_factor_levels(shift) if not er else er_frame(er_runs(shift, -1.0, 0.0, "dataset", BASE)[0])
    d = factors._prep(frame)
    for lab, a, b, f in factors.items():
        if lab == label:
            x = factors.diffs(d, a, b, f)
            x = x.assign(pair=x.dataset.map(S.pair_of))
            per = x.groupby(["pair", "corruption"])["diff"].mean().unstack("corruption")
            return (per[0.2] - per[0.0]).dropna()
    raise KeyError(label)


def loss_by_pair(df, sel):
    d = df[sel(df) & df.corruption.isin([-1.0, 0.0])]
    g = d.groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption").dropna()
    g["loss"] = g[-1.0] - g[0.0]
    g = g.reset_index()
    g["pair"] = g.dataset.map(S.pair_of)
    return g.groupby("pair").loss.mean()


def general(df):
    return (df.rep_family == "pretrained") & df.rep.isin(Q.GENERAL)


def scratch_tf(df):
    return ((df.rep_family == "scratch") & (df.rep == "word") & (df.model == "transformer")
            & (df.handling == "zero") & (pd.to_numeric(df.emb_init_std) == 0.02)
            & (pd.to_numeric(df.heads) == 4) & df.vocab_cap.isna())


def table(rows, cols):
    say("| " + " | ".join(cols) + " |")
    say("| " + " | ".join("---" for _ in cols) + " |")
    for r in rows:
        say("| " + " | ".join(str(v) for v in r) + " |")
    say()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/out_stage_d")
    a = ap.parse_args(argv)
    R = Path(a.results)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    grid, _ = load_results(str(R))
    sbc, sd = jl(str(R / "runs_shift.jsonl")), jl(str(R / "runs_shift_d.jsonl"))
    mg, msbc, msd = (jl(str(R / f)) for f in ("runs_modern.jsonl", "runs_shift_modern.jsonl",
                                               "runs_shift_d_modern.jsonl"))
    s_all = pd.concat([sbc, sd], ignore_index=True)
    say("# Stage D and the review round (PROTOCOL items 17 and 18)")
    say()
    say(f"Rows: grid {len(grid)}, step-74 grid {len(mg)}, shifts B/C {len(sbc)}, stage D {len(sd)}, "
        f"step-74 shifts B/C {len(msbc)}, step-74 stage D {len(msd)}.")
    say(f"Stage D pairs: {sorted(sd.dataset.map(S.pair_of).unique())}")
    say()

    # ---------------- item 17
    say("## Item 17: confirmatory family (Holm over 4)")
    rows17 = []
    lg, lr = loss_by_pair(sbc, general), loss_by_pair(msbc, lambda d: d.rep_family == "random_init")
    x = (lr - lg).dropna()
    rows17.append(["H1 shift: pretrained loses less than random weights", f"{x.mean():+.3f}", len(x),
                   (x > 0).sum(), wil(x, "greater")])
    gp = grid[general(grid) & (pd.to_numeric(grid.train_frac) == 1.0)]
    gr = mg[mg.rep_family == "random_init"]

    def per_ds(d):
        d = d.assign(corruption=pd.to_numeric(d.corruption))
        return d.groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption")
    P, Rr = per_ds(gp), per_ds(gr)
    j = P.join(Rr, lsuffix="_p", rsuffix="_r", how="inner")
    c = j["0.0_p"] - j["0.0_r"]
    rows17.append(["H2 clean: pretrained higher than random weights", f"{c.mean():+.3f}", len(c), (c > 0).sum(),
                   wil(c, "greater")])
    u = (j["0.0_p"] - j["0.2_p"]) - (j["0.0_r"] - j["0.2_r"])
    rows17.append(["H3 unseen words: loss differs (pretrained minus random)", f"{u.mean():+.3f}", len(u),
                   (u > 0).sum(), wil(u, "two-sided")])
    ln = loss_by_pair(msbc, lambda d: d.rep_family == "pretrained")
    lt = loss_by_pair(sbc, scratch_tf)
    h4 = (lt - ln).dropna()
    rows17.append(["H4 shift: new encoders lose less than word Transformer", f"{h4.mean():+.3f}", len(h4),
                   (h4 > 0).sum(), wil(h4, "greater")])
    ph = holm([r[4] for r in rows17])
    table([[r[0], r[1], r[2], r[3], p_str(r[4]), p_str(h)] for r, h in zip(rows17, ph)],
          ["Hypothesis", "Mean effect", "n", "Positive", "p", "Holm p"])

    # ---------------- item 18 (i)
    say("## Item 18 (i): setup-level correlation on stage D")
    sc = setup_scores(pd.concat([grid, mg], ignore_index=True), pd.concat([sd, msd], ignore_index=True))
    r, p = S.perm_spearman(sc.loss_unseen, sc.loss_shift)
    lo, hi = boot_ci(sc.loss_unseen, sc.loss_shift)
    verdict = "TRANSFER" if (r > 0 and p < ALPHA) else ("NO STRONG TRANSFER" if hi < 0.5 else "INCONCLUSIVE")
    say(f"Setups: {len(sc)}. Spearman rho = {r:.3f}, one-sided p = {p_str(p)}, 95 % bootstrap CI "
        f"[{lo:.3f}, {hi:.3f}]. Decision: {verdict}.")
    sc.round(5).to_csv(o / "setup_scores.csv")
    es = er_setup(pd.concat([grid, mg], ignore_index=True), pd.concat([sd, msd], ignore_index=True))
    r2, p2 = S.perm_spearman(es.er_unseen, es.er_shift)
    lo2, hi2 = boot_ci(es.er_unseen, es.er_shift)
    say(f"Check with effective robustness: setups {len(es)}, rho = {r2:.3f}, one-sided p = {p_str(p2)}, "
        f"CI [{lo2:.3f}, {hi2:.3f}].")
    say()

    # ---------------- item 18 (ii)
    say("## Item 18 (ii): replication on the 8 stage D pairs (one-sided, Holm over 4)")
    rep = []
    x1 = per_pair_contrast(sd, "Pretrained encoder (fine-tuned) vs Transformer from scratch")
    rep.append(["Fine-tuned encoder loses less than word Transformer", x1])
    x2 = (loss_by_pair(msd, lambda d: d.rep_family == "random_init") - loss_by_pair(sd, general)).dropna()
    rep.append(["Fine-tuned encoder loses less than random weights", x2])
    rep.append(["BPE 1,000 loses less than 8,000 (raw loss)", per_pair_contrast(sd, "BPE vocabulary 1,000 vs 8,000")])
    rep.append(["BPE 1,000 higher effective robustness than 8,000",
                per_pair_contrast(sd, "BPE vocabulary 1,000 vs 8,000", er=True)])
    ps = [wil(v, "greater") for _, v in rep]
    table([[n, f"{v.mean():+.3f}", len(v), int((v > 0).sum()), p_str(p_), p_str(h)]
           for (n, v), p_, h in zip(rep, ps, holm(ps))],
          ["Test", "Mean effect", "Pairs", "Positive", "p", "Holm p"])

    # ---------------- item 18 (iii)
    say("## Item 18 (iii): equivalence on all 21 pairs (TOST, margin 0.01, Holm over 11)")
    eq_labels = ["Unknown words built from subwords vs zero vector", "Unknown words: one trained vector vs zero vector",
                 "Unknown words: random vectors vs zero vector", "Unknown words: one untrained vector vs zero vector",
                 "Embedding scale 0.02 vs 1.0", "CNN vs pooling (words)", "Transformer vs pooling (words)",
                 "Word vocabulary cap 2,000 vs no cap", "Word vocabulary cap 10,000 vs no cap",
                 "BPE vocabulary 32,000 vs 8,000", "TF-IDF characters vs TF-IDF words (LR)"]
    eq = []
    for lab in eq_labels:
        v = per_pair_contrast(s_all, lab)
        p_lo, p_hi = wil(v + MARGIN, "greater"), wil(v - MARGIN, "less")
        eq.append([lab, v, max(p_lo, p_hi)])
    hq = holm([e[2] for e in eq])
    table([[n, f"{v.mean():+.4f}", f"[{v.quantile(.05):+.3f}, {v.quantile(.95):+.3f}]", len(v), p_str(p_),
            p_str(h), "equivalent" if h < ALPHA else "not shown"] for (n, v, p_), h in zip(eq, hq)],
          ["Contrast", "Mean effect", "5-95 % of pairs", "Pairs", "TOST p", "Holm p", "Result"])

    # ---------------- item 18 (iv)
    say("## Item 18 (iv): primary test of item 16 and the 17 contrasts")
    table4 = factors.contrast_table(grid)
    for lab, df in (("stage D (8 pairs)", sd), ("all 21 pairs", s_all)):
        t, _ = S.contrast_effects(df)
        v, lines = S.decision(t, table4)
        say(f"**{lab}:** " + " ".join(lines[1:4]))
        say()
    t, per = S.contrast_effects(s_all)
    t.round(5).to_csv(o / "contrasts_21.csv", index=False)
    groups = {"amazon": "amazon", "ng": "newsgroups", "reviews_pl": "polish",
              "nli": "mnli", "news": "huffpost"}

    def grp(pair):
        for k, g in groups.items():
            if str(pair).startswith(k):
                return g
        return pair
    per["group"] = per.pair.map(grp)
    rows = []
    for lab, sub in per.groupby("contrast", sort=False):
        try:
            m = smf.mixedlm("robust ~ 1", sub, groups=sub["group"]).fit(reml=True)
            est, pm = float(m.params["Intercept"]), float(m.pvalues["Intercept"])
        except Exception:
            est, pm = np.nan, np.nan
        rows.append([lab, est, pm])
    hm = holm([r[2] for r in rows])
    tt = t.set_index("contrast")
    table([[lab, f"{tt.loc[lab, 'robust']:+.3f}", int(tt.loc[lab, "robust_n"]), p_str(tt.loc[lab, "robust_p_holm"]),
            f"{est:+.3f}", p_str(h)] for (lab, est, _), h in zip(rows, hm)],
          ["Contrast", "Effect (21 pairs)", "Pairs", "Holm p (Wilcoxon)", "Mixed-model effect", "Holm p (mixed)"])
    say(f"Corpus groups: {per.group.nunique()} ({', '.join(sorted(per.group.unique()))}).")
    (o / "stage_d.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
