"""Real words against pseudo-words for each representation (article, Section 5.3).

The real-word control scores a part of the grid runs again. Each control run is matched to its grid run by
`source_run_key`. The loss is macro-F1 at rho = 0 minus macro-F1 at rho = 0.2. Test: Wilcoxon signed-rank
test of the two losses, paired by dataset (mean over the runs of a dataset).

    python -m analysis.realword_by_rep --results results --out analysis/out
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

GRID = ("runs_pc_cpu_sparse.jsonl", "runs_pc_gpu_scratch.jsonl", "runs_pc_gpu_pretrained.jsonl")
TOL = 1e-12


def losses(grid: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """One row per control run: dataset, representation, handling and the two losses."""
    g = grid[pd.to_numeric(grid.train_frac) == 1.0]
    g = g.assign(corruption=pd.to_numeric(g.corruption)).groupby(["run_key", "corruption"]).macro_f1.mean().unstack()
    r = real.assign(corruption=pd.to_numeric(real.corruption))
    meta = r.drop_duplicates("source_run_key").set_index("source_run_key")[["dataset", "rep_family", "rep", "handling"]]
    f = r.groupby(["source_run_key", "corruption"]).macro_f1.mean().unstack()
    d = meta.join(pd.DataFrame({"pseudo": g[0.0] - g[0.2], "clean": g[0.0]}), how="inner")
    d["real"] = d.clean - f[0.2]
    return d.dropna(subset=["pseudo", "real"])


def table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, rep, handling), q in d.groupby(["rep_family", "rep", "handling"], dropna=False):
        if fam not in ("sparse", "scratch", "bpe"):
            continue
        m = q.groupby("dataset")[["pseudo", "real"]].mean()
        x = m.real - m.pseudo
        p = float(wilcoxon(x).pvalue) if (x.abs() > TOL).any() else 1.0
        rows.append(dict(family=fam, rep=rep, handling=handling, runs=len(q), datasets=len(m),
                         loss_pseudo=m.pseudo.mean(), loss_real=m.real.mean(), diff=x.mean(),
                         max_abs_diff=x.abs().max(), p=p))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/out")
    a = ap.parse_args(argv)
    r, o = Path(a.results), Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    grid = pd.concat([pd.read_json(r / f, lines=True) for f in GRID], ignore_index=True)
    t = table(losses(grid, pd.read_json(r / "runs_realword.jsonl", lines=True)))
    t.to_csv(o / "realword_by_rep.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
