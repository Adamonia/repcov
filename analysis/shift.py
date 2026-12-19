"""Natural domain shifts (PROTOCOL item 16): do the design effects on robustness hold for real shifts?

Input: the grid rows of runs_shift.jsonl (configs/shift.yaml). Level -1 = source-domain test set, level 0 =
target-domain test set. Loss under shift = macro-F1 at level -1 minus macro-F1 at level 0.

For each of the 17 contrasts of item 15 (analysis/factors.py): per directed shift, the effect on the loss
(loss of A minus loss of B; positive = B loses less), then the mean over the directions of one pair. The pair
is the unit of analysis. Primary test: Spearman correlation, over the contrasts, between the pseudo-word
effect of Table 4 and the mean effect over pairs; one-sided permutation test, 10,000 permutations, seed 0.

Usage: python -m analysis.shift --shift results/runs_shift.jsonl --results results --out analysis/out
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import factors
from .article_tables import fmt_p, holm

IN_DOMAIN, TARGET = -1.0, 0.0
N_PERM, ALPHA = 10000, 0.05


def pair_of(name: str) -> str:
    return str(name).split("__")[0]


def as_factor_levels(shift: pd.DataFrame) -> pd.DataFrame:
    """Map the shift levels to the levels that analysis/factors.py reads: in-domain -> 0.0, target -> 0.2.

    Then factors.summarise gives "robust" = (B - A at target) - (B - A in-domain) = loss of A - loss of B."""
    d = shift[shift.corruption.isin([IN_DOMAIN, TARGET])].copy()
    d["corruption"] = d.corruption.map({IN_DOMAIN: 0.0, TARGET: 0.2})
    return d


def contrast_effects(shift: pd.DataFrame) -> pd.DataFrame:
    """One row per contrast: mean effect over pairs, 95 % bootstrap interval, Wilcoxon p, Holm p, n pairs.

    Also the effects on in-domain and target macro-F1 (columns clean_* and target_*)."""
    d = factors._prep(as_factor_levels(shift))
    rows, per_pair = [], []
    for label, a, b, factor in factors.items():
        x = factors.diffs(d, a, b, factor)
        if len(x):
            x = x.assign(dataset=x.dataset.map(pair_of))
        s = factors.summarise(x)
        rows.append({"contrast": label, **{k.replace("rho02", "target"): v for k, v in s.items()}})
        if len(x):
            per = x.groupby(["dataset", "corruption"])["diff"].mean().unstack("corruption")
            if 0.0 in per and 0.2 in per:
                for p, v in (per[0.2] - per[0.0]).dropna().items():
                    per_pair.append({"contrast": label, "pair": p, "robust": v})
    t = pd.DataFrame(rows)
    for c in ("clean", "target", "robust"):
        if f"{c}_p" in t:
            t[f"{c}_p_holm"] = holm(t[f"{c}_p"].values)
    return t, pd.DataFrame(per_pair)


def perm_spearman(x, y, n=N_PERM, seed=0):
    """Spearman rho and one-sided permutation p (rho greater than under random pairing)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(n)])
    return float(r), float((1 + np.sum(null >= r - 1e-12)) / (n + 1))


def losses(shift: pd.DataFrame) -> pd.DataFrame:
    """Loss under shift per setup family and pair (mean over directions, seeds and setups)."""
    d = shift[shift.corruption.isin([IN_DOMAIN, TARGET])].copy()
    large = d.rep.astype(str).str.contains("Embedding-4B")  # stage C embedder: its own row, so "frozen" stays as in B
    d.loc[large, "rep_family"] = "frozen_4b"
    g = d.groupby(["dataset", "rep_family", "run_key", "corruption"]).macro_f1.mean().unstack("corruption")
    g = g.dropna()
    g["loss"] = g[IN_DOMAIN] - g[TARGET]
    g = g.reset_index()
    g["pair"] = g.dataset.map(pair_of)
    by = g.groupby(["pair", "rep_family"]).agg(in_domain=(IN_DOMAIN, "mean"), target=(TARGET, "mean"),
                                               loss=("loss", "mean"))
    return by.reset_index()


def decision(t: pd.DataFrame, table4: pd.DataFrame) -> tuple[str, list[str]]:
    m = t[["contrast", "robust", "robust_n"]].merge(table4[["contrast", "robust"]], on="contrast",
                                                    suffixes=("_shift", "_pseudo")).dropna()
    if len(m) < 3:
        return "NO RESULT", [f"Only {len(m)} contrasts have both effects; the test needs at least 3."]
    r, p = perm_spearman(m.robust_pseudo, m.robust_shift)
    same = int((np.sign(m.robust_pseudo) == np.sign(m.robust_shift)).sum())
    verdict = "TRANSFER" if (r > 0 and p < ALPHA) else "NO TRANSFER"
    lines = [f"Contrasts with both effects: {len(m)}; pairs per contrast: {int(m.robust_n.min())}-"
             f"{int(m.robust_n.max())}.",
             f"Spearman rho (pseudo-word effect vs natural-shift effect) = {r:.3f}, one-sided permutation p = "
             f"{fmt_p(p)} ({N_PERM:,} permutations).",
             f"Same sign: {same} of {len(m)} contrasts.",
             f"Decision: {verdict}. Rule: TRANSFER if rho > 0 with p < {ALPHA}."]
    if "robust_p_holm" in t:
        sig = t[t.robust_p_holm < ALPHA]
        lines.append(f"Contrasts with Holm p < {ALPHA} (confirmatory in stage C, 13 pairs): "
                     + ("; ".join(f"{r.contrast} {r.robust:+.3f} (p = {fmt_p(r.robust_p_holm)})"
                                  for r in sig.itertuples()) or "none") + ".")
    return verdict, lines


def run(out_dir, shift_path, results) -> list[str]:
    from .common import load_results
    shift, info = load_results(shift_path)
    if shift.empty:
        raise SystemExit(f"no ok rows in {shift_path}")
    pseudo, _ = load_results(results)
    table4 = factors.contrast_table(pseudo)
    t, per_pair = contrast_effects(shift)
    verdict, lines = decision(t, table4)
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    t = t.merge(table4[["contrast", "robust"]].rename(columns={"robust": "pseudo_robust"}), on="contrast",
                how="left")
    t.round(5).to_csv(o / "shift_contrasts.csv", index=False)
    per_pair.round(5).to_csv(o / "shift_contrasts_by_pair.csv", index=False)
    lo = losses(shift)
    lo.round(5).to_csv(o / "shift_losses.csv", index=False)
    fam = lo.groupby("rep_family")[["in_domain", "target", "loss"]].mean().sort_values("loss")
    pairs = sorted(shift.dataset.map(pair_of).unique())
    lines = [f"Shift rows: {len(shift)} ok; directed shifts: {shift.dataset.nunique()}; pairs: {len(pairs)} "
             f"({', '.join(pairs)})."] + lines + \
            ["Mean loss under shift by family (in-domain macro-F1 minus target macro-F1): "
             + "; ".join(f"{k} {v.loss:.3f}" for k, v in fam.iterrows()) + "."]
    (o / "shift_decision.md").write_text(f"# Natural domain shifts (PROTOCOL item 16): {verdict}\n\n"
                                         + "\n".join("- " + l for l in lines) + "\n", encoding="utf-8")
    for l in lines:
        print(l)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shift", default="results/runs_shift.jsonl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/out")
    a = ap.parse_args(argv)
    run(a.out, a.shift, a.results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
