"""Recommender kill test (PROTOCOL item 14): do cheap dataset statistics tell which representation to use?

Scenario = (dataset, corruption level rho) on the full training set. Candidates = every setup that has
runs on all 22 datasets (mean macro-F1 over seeds). For each candidate, a ridge regression predicts its
macro-F1 minus the macro-F1 of the fine-tuned encoder from the dataset statistics. The recommendation is
the candidate with the highest prediction (the fine-tuned encoder has 0). Leave one dataset out.

Regret = best macro-F1 of the scenario minus macro-F1 of the chosen setup. Baseline = the setup with the
best mean macro-F1 on the training datasets (chosen again in every fold).

Usage: python -m analysis.recommend --results results --out analysis/out
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["log_n_train", "n_classes", "polish", "oov_rate", "under5_rate", "type_oov_rate", "trunc_rate",
            "jsd_train_test", "domain_specificity", "zipf_alpha", "rho"]
REF = "pretrained|encoder|finetune"
# Decision rule, fixed before the run (PROTOCOL item 14 c).
MIN_CUT = 0.25
ALPHA = 0.05


def setup_name(r) -> str:
    if r.rep_family == "pretrained":
        return f"pretrained|encoder|{r.model}"
    parts = [r.rep_family, str(r.rep).split("/")[-1], r.model]
    if r.rep_family == "scratch":
        parts += [str(r.handling), f"init{r.emb_init_std:g}"]
    if r.rep_family == "bpe":
        parts += [f"v{int(r.bpe_vocab)}"]
    return "|".join(parts)


def tables(results: str):
    from .common import load_results
    d, _ = load_results(results)
    d = d[(d.train_frac == 1.0) & d.vocab_cap.isna()].copy()
    d["setup"] = [setup_name(r) for r in d.itertuples()]
    f1 = d.groupby(["dataset", "corruption", "setup"]).macro_f1.mean().unstack("setup")
    f1 = f1.loc[:, f1.notna().all()]  # candidates with runs on every dataset and level
    ref = d[(d.rep_family == "scratch") & (d.rep == "word") & (d.model == "pool") & (d.handling == "zero")]
    x = ref.groupby(["dataset", "corruption"]).agg(
        n_train=("n_train_used", "mean"), n_classes=("n_classes", "mean"), language=("language", "first"),
        **{c: (c, "mean") for c in FEATURES if c not in ("log_n_train", "n_classes", "polish", "rho")})
    x["log_n_train"] = np.log10(x.n_train)
    x["polish"] = (x.language == "pl").astype(float)
    x["rho"] = x.index.get_level_values("corruption")
    return f1, x.loc[f1.index, FEATURES]


def evaluate(f1: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ds = f1.index.get_level_values("dataset")
    rel = f1.sub(f1[REF], axis=0)
    rows = []
    for d in ds.unique():
        tr, te = ds != d, ds == d
        pred = pd.DataFrame(0.0, index=f1.index[te], columns=f1.columns)
        for s in f1.columns:
            if s == REF:
                continue
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
            m.fit(x.values[tr], rel[s].values[tr])
            pred[s] = m.predict(x.values[te])
        base = f1[tr].mean().idxmax()
        for idx in f1.index[te]:
            best = f1.loc[idx].max()
            pick = pred.loc[idx].idxmax()
            rows.append(dict(dataset=idx[0], rho=idx[1], best_setup=f1.loc[idx].idxmax(), pick=pick, baseline=base,
                             regret_model=best - f1.loc[idx, pick], regret_baseline=best - f1.loc[idx, base],
                             regret_ref=best - f1.loc[idx, REF]))
    return pd.DataFrame(rows)


def run(out: str, results: str) -> list[str]:
    from scipy.stats import wilcoxon
    f1, x = tables(results)
    r = evaluate(f1, x)
    per = r.groupby("dataset")[["regret_model", "regret_baseline", "regret_ref"]].mean()
    diff = per.regret_baseline - per.regret_model
    p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
    cut = diff.mean() / per.regret_baseline.mean() if per.regret_baseline.mean() > 0 else 0.0
    go = p < ALPHA and cut >= MIN_CUT
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    r.round(5).to_csv(o / "recommend_scenarios.csv", index=False)
    by_rho = r.groupby("rho")[["regret_model", "regret_baseline", "regret_ref"]].mean()
    by_rho.round(5).to_csv(o / "recommend_by_rho.csv")
    lines = [f"Scenarios: {len(r)} ({r.dataset.nunique()} datasets x {r.rho.nunique()} levels), "
             f"{f1.shape[1]} candidate setups.",
             f"Mean regret (macro-F1 below the best setup): recommender {per.regret_model.mean():.4f}, "
             f"baseline {per.regret_baseline.mean():.4f}, always fine-tuned encoder {per.regret_ref.mean():.4f}.",
             "By rho: " + "; ".join(f"{k:g}: model {v.regret_model:.4f}, baseline {v.regret_baseline:.4f}"
                                    for k, v in by_rho.iterrows()),
             f"Regret cut: {cut:.0%} of the baseline regret, Wilcoxon p (greater) = {p:.3g}.",
             f"Decision: {'GO' if go else 'STOP'}.",
             f"Rule: GO if the recommender cuts the mean regret of the baseline by >= {MIN_CUT:.0%} with p < {ALPHA}."]
    (o / "recommend_decision.md").write_text("# Decision (PROTOCOL item 14 c): " + ("GO" if go else "STOP")
                                             + "\n\n" + "\n".join("- " + l for l in lines) + "\n", encoding="utf-8")
    for l in lines:
        print(l)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/out")
    a = ap.parse_args(argv)
    run(a.out, a.results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
