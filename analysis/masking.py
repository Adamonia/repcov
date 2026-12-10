"""Deletion and masking control and the natural shift test (PROTOCOL item 12): tables and the decision.

Reads results/masking.jsonl (repcov.masking). The TF-IDF reference comes from the grid rows (pseudo-words)
and the real-word rows (I3R) of TF-IDF of words + LR on the full training set.

Per family, the values of each run are averaged per dataset, then over datasets. Differences are tested
with the Wilcoxon signed-rank test over datasets, Holm correction over the differences of one family.
The decision follows the rule of PROTOCOL item 12 (c), fixed before the runs.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .article_tables import holm, wilcoxon_p

CONDITIONS = ["clean|none", "clean|unseen", "pseudo|none", "pseudo|inserted", "pseudo|unseen",
              "real|none", "real|inserted", "real|unseen", "delete|none"]
# name: (minuend, subtrahend). Positive values = the first condition has the higher macro-F1.
DIFFS = {
    "loss_pseudo": ("clean|none", "pseudo|none"),
    "loss_real": ("clean|none", "real|none"),
    "loss_delete": ("clean|none", "delete|none"),
    "insertion_effect": ("delete|none", "pseudo|none"),
    "oracle_gain_pseudo": ("pseudo|inserted", "pseudo|none"),
    "oracle_gain_real": ("real|inserted", "real|none"),
    "fix_gain_pseudo": ("pseudo|unseen", "pseudo|none"),
    "fix_gain_real": ("real|unseen", "real|none"),
    "fix_cost_clean": ("clean|none", "clean|unseen"),
}
FAMILY_NAMES = {"pretrained": "Fine-tuned", "bpe": "BPE", "frozen": "Frozen", "sparse": "Sparse"}
# PROTOCOL item 12 (c)
GO_R_PSEUDO, GO_R_REAL, STOP_R_PSEUDO = 0.5, 0.25, 0.25
GO_COST, STOP_COST, ALPHA = 0.01, 0.02, 0.05


def load(results_dir: str) -> pd.DataFrame:
    p = os.path.join(results_dir, "masking.jsonl")
    if not os.path.isfile(p):
        return pd.DataFrame()
    rows = []
    for line in open(p, encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d = d[d.status == "ok"]
    return d.drop_duplicates(["experiment", "source_run_key", "condition"], keep="last")


def wide(d: pd.DataFrame, experiment: str, value: str = "macro_f1") -> pd.DataFrame:
    """One row per run, one column per condition."""
    e = d[d.experiment == experiment]
    if e.empty:
        return pd.DataFrame()
    return e.pivot_table(index=["source_run_key", "dataset", "family", "rep"], columns="condition",
                         values=value, aggfunc="first").reset_index()


def add_diffs(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    for name, (a, b) in DIFFS.items():
        w[name] = w[a] - w[b] if a in w and b in w else np.nan
    return w


def per_dataset(w: pd.DataFrame, family: str) -> pd.DataFrame:
    cols = [c for c in CONDITIONS if c in w] + list(DIFFS)
    return w[w.family == family].groupby("dataset")[cols].mean()


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.RandomState(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def family_table(w: pd.DataFrame) -> pd.DataFrame:
    """Per family and difference: mean over datasets, 95 % bootstrap interval, Wilcoxon p, Holm p."""
    out = []
    for fam in [f for f in FAMILY_NAMES if f in set(w.family)]:
        g = per_dataset(w, fam)
        names = [n for n in DIFFS if g[n].notna().any()]
        ps = [wilcoxon_p(g[n].dropna().values) for n in names]
        for n, p_raw, p in zip(names, ps, holm(ps)):
            lo, hi = boot_ci(g[n])
            out.append(dict(family=FAMILY_NAMES[fam], measure=n, mean=float(g[n].mean()), ci_low=lo, ci_high=hi,
                            n_datasets=int(g[n].notna().sum()), runs=int((w.family == fam).sum()),
                            p_raw=p_raw, p=p))
    return pd.DataFrame(out)


def condition_table(w: pd.DataFrame) -> pd.DataFrame:
    """Mean macro-F1 per family and condition (mean over datasets of the dataset means)."""
    out = []
    for fam in [f for f in FAMILY_NAMES if f in set(w.family)]:
        g = per_dataset(w, fam)
        row = dict(family=FAMILY_NAMES[fam], runs=int((w.family == fam).sum()), datasets=len(g))
        row.update({c: float(g[c].mean()) for c in CONDITIONS if c in g})
        out.append(row)
    return pd.DataFrame(out)


def tfidf_losses(results_dir: str) -> pd.DataFrame:
    """Per dataset: macro-F1 loss of TF-IDF of words + LR from rho = 0 to 0.2 (pseudo: grid; real: I3R)."""
    from .common import load_results
    out = {}
    for kind in ("pseudo", "real"):
        df, _ = load_results(results_dir, kind=kind)
        if df.empty:
            continue
        s = df[(df.rep == "tfidf_word") & (df.model == "lr") & (df.train_frac == 1.0) & df.vocab_cap.isna()]
        m = s.groupby(["dataset", "corruption"]).macro_f1.mean().unstack()
        if 0.0 in m and 0.2 in m:
            out[kind] = m[0.0] - m[0.2]
    return pd.DataFrame(out)


def reproduction(w: pd.DataFrame, results_dir: str) -> dict:
    """Mean absolute difference to the original scores, for runs whose sample is the whole test set."""
    from .common import load_results
    res = {}
    full = w[w.n_test == w.n_docs] if "n_test" in w else w.iloc[0:0]
    if full.empty:
        return res
    if "source_macro_f1" in full:
        res["clean"] = float((full["clean|none"] - full["source_macro_f1"]).abs().mean())
    for kind, cond, key in (("pseudo", "pseudo|none", "run_key"), ("real", "real|none", "source_run_key")):
        df, _ = load_results(results_dir, kind=kind)
        if df.empty or cond not in full or key not in df:
            continue
        ref = df[df.corruption == 0.2].drop_duplicates(key).set_index(key).macro_f1
        x = full.set_index("source_run_key")[cond]
        both = x.index.intersection(ref.index)
        if len(both):
            res[kind] = float((x[both] - ref[both]).abs().mean())
    return res


def shift_table(d: pd.DataFrame) -> pd.DataFrame:
    w = wide(d, "shift")
    if w.empty:
        return w
    share = wide(d, "shift", "masked_share")
    w = w.merge(share[["source_run_key", "clean|unseen", "out|unseen"]].rename(
        columns={"clean|unseen": "masked_clean", "out|unseen": "masked_out"}), on="source_run_key")
    w["shift_loss"] = w["clean|none"] - w["out|none"]
    w["fix_gain_out"] = w["out|unseen"] - w["out|none"]
    w["fix_cost_in"] = w["clean|none"] - w["clean|unseen"]
    cols = ["clean|none", "clean|unseen", "out|none", "out|unseen", "shift_loss", "fix_gain_out",
            "fix_cost_in", "masked_clean", "masked_out"]
    g = w.groupby(["family", "rep"])[cols].mean()
    g["runs"] = w.groupby(["family", "rep"]).size()
    g = g.reset_index()
    g["family"] = g.family.map(FAMILY_NAMES).fillna(g.family)
    return g


def decision(w: pd.DataFrame, tfidf: pd.DataFrame, shift: pd.DataFrame) -> tuple[str, list[str]]:
    """The rule of PROTOCOL item 12 (c). Returns (verdict, lines)."""
    if w.empty or "pretrained" not in set(w.family):
        return "UNDECIDED", ["No fine-tuned runs in the corrupt experiment."]
    g = per_dataset(w, "pretrained")
    lines, val = [], {}
    for kind in ("pseudo", "real"):
        gain, loss = g.get(f"fix_gain_{kind}"), g.get(f"loss_{kind}")
        if gain is None or gain.isna().all() or kind not in tfidf:
            val[kind] = dict(R=np.nan, G=np.nan, E=np.nan, n=0)
            continue
        ds = gain.dropna().index.intersection(tfidf[kind].dropna().index)
        e = (loss[ds] - tfidf[kind][ds])
        val[kind] = dict(R=float(gain[ds].mean() / e.mean()) if e.mean() > 0 else np.nan,
                         G=float(gain[ds].mean()), E=float(e.mean()), n=len(ds))
    cost = g["fix_cost_clean"].dropna()
    ps = holm([wilcoxon_p(g["fix_gain_pseudo"].dropna().values),
               wilcoxon_p(g["fix_gain_real"].dropna().values) if "fix_gain_real" in g else np.nan,
               wilcoxon_p(cost.values)])
    rp, rr, c = val["pseudo"]["R"], val["real"]["R"], float(cost.mean()) if len(cost) else np.nan
    for kind, p in (("pseudo", ps[0]), ("real", ps[1])):
        v = val[kind]
        lines.append(f"{kind}-words: fix gain G = {v['G']:+.4f}, extra loss over TF-IDF E = {v['E']:+.4f}, "
                     f"R = G / E = {v['R']:.2f} ({v['n']} datasets), Holm p (G) = {p:.3g}")
    lines.append(f"cost of the fix on clean text C = {c:+.4f}, Holm p = {ps[2]:.3g}")
    if not np.isfinite(rp) or not np.isfinite(c):
        return "UNDECIDED", lines + ["Missing values: no decision."]
    if rp < STOP_R_PSEUDO or c > STOP_COST:
        return "STOP", lines + ["Rule: R (pseudo) < 0.25 or C > 0.02, so STOP: no method article."]
    go = (rp >= GO_R_PSEUDO and np.isfinite(rr) and rr >= GO_R_REAL and val["pseudo"]["G"] > 0
          and val["real"]["G"] > 0 and ps[0] < ALPHA and ps[1] < ALPHA and c <= GO_COST)
    if go:
        return "GO", lines + ["Rule: all GO conditions hold, so GO: a method article."]
    ft = shift[shift.family == FAMILY_NAMES["pretrained"]] if not shift.empty else shift
    if ft.empty:
        return "UNDECIDED", lines + ["Between STOP and GO: the shift test decides, but it has no fine-tuned rows."]
    runs = ft.runs.values
    gain = float(np.average(ft.fix_gain_out.values, weights=runs))
    cost_in = float(np.average(ft.fix_cost_in.values, weights=runs))
    lines.append(f"shift test (fine-tuned, {int(runs.sum())} runs): fix gain on OUT = {gain:+.4f}, "
                 f"cost on IN = {cost_in:+.4f}")
    if gain > 0 and cost_in <= GO_COST:
        return "GO", lines + ["Rule: between STOP and GO, and the shift test is positive, so GO."]
    return "STOP", lines + ["Rule: between STOP and GO, and the shift test is not positive, so STOP."]


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    """Column names without "|", which breaks Markdown tables."""
    return df.rename(columns=lambda c: c.replace("|", " / ") if isinstance(c, str) else c)


def run(out: str, results_dir: str) -> list[str]:
    from .common import Skip, save_table
    d = load(results_dir)
    if d.empty:
        raise Skip("no masking.jsonl")
    lines = []
    w = wide(d, "corrupt")
    if not w.empty:
        meta = d[d.experiment == "corrupt"].drop_duplicates("source_run_key").set_index("source_run_key")
        for col in ("n_docs", "n_test", "source_macro_f1"):
            w[col] = w.source_run_key.map(meta[col])
        w = add_diffs(w)
        save_table(_plain(condition_table(w)), out, "article_masking_conditions",
                   "Mean macro-F1 per family and condition (mean over datasets)")
        save_table(family_table(w), out, "article_masking_tests",
                   "Differences per family: mean over datasets, 95 % bootstrap CI, Wilcoxon over datasets, "
                   "Holm over the differences of one family")
        rep = reproduction(w, results_dir)
        lines.append("Corrupt experiment: %d runs on %d datasets. Reproduction (mean |difference| to the "
                     "original score, whole-test runs): %s." % (
                         w.source_run_key.nunique(), w.dataset.nunique(),
                         ", ".join(f"{k} {v:.4f}" for k, v in rep.items()) or "no whole-test runs"))
    sh = shift_table(d)
    if not sh.empty:
        save_table(_plain(sh), out, "article_shift", "PolEmo 2.0: in-domain (clean) and out-of-domain (out) test sets, "
                   "without and with the unseen mask; mean over runs")
        lines.append("Shift experiment: %d runs." % int(sh.runs.sum()))
    verdict, dl = decision(w, tfidf_losses(results_dir), sh)
    with open(os.path.join(out, "masking_decision.md"), "w", encoding="utf-8") as fh:
        fh.write("# Decision (PROTOCOL item 12 c): %s\n\n" % verdict)
        fh.write("\n".join("- " + x for x in dl) + "\n")
    return lines + ["Decision: %s." % verdict] + dl


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=os.path.join("analysis", "out"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for line in run(a.out, a.results):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
