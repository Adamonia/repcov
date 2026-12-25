"""Main tables of the article on all 21 shift pairs, with raw loss and effective robustness (ER).

Table A: the 17 contrasts on clean text, unseen words (raw loss, ER) and shift (raw loss, ER), Holm per column.
Table B: loss, relative loss and ER under shift per family, against sparse models.
Output: analysis/out_21/*.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import factors
from . import shift as S
from .article_tables import holm
from .common import load_results
from .review import er_frame, er_runs
from .stage_d import BASE, wil


def contrasts(frame, pairs=False):
    d = factors._prep(frame)
    rows = []
    for lab, a, b, f in factors.items():
        x = factors.diffs(d, a, b, f)
        if pairs:
            x = x.assign(dataset=x.dataset.map(S.pair_of))
        rows.append({"contrast": lab, **factors.summarise(x)})
    t = pd.DataFrame(rows).set_index("contrast")
    for c in ("clean", "robust"):
        t[f"{c}_h"] = holm(t[f"{c}_p"].values)
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/out_21")
    a = ap.parse_args(argv)
    R, o = Path(a.results), Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    grid, _ = load_results(str(R))
    s = pd.concat([load_results(str(R / f))[0] for f in ("runs_shift.jsonl", "runs_shift_d.jsonl")], ignore_index=True)
    g = grid[(pd.to_numeric(grid.train_frac) == 1.0) & grid.corruption.isin([0.0, 0.2])]
    raw, er = contrasts(grid), contrasts(er_frame(er_runs(g, 0.0, 0.2, "dataset", BASE)[0]))
    runs = er_runs(s, -1.0, 0.0, "dataset", BASE)[0]
    sh, sher = contrasts(S.as_factor_levels(s), True), contrasts(er_frame(runs), True)
    t = pd.DataFrame({"clean": raw.clean, "clean_h": raw.clean_h, "unseen": raw.robust, "unseen_h": raw.robust_h,
                      "unseen_er": er.robust, "unseen_er_h": er.robust_h, "shift": sh.robust, "shift_h": sh.robust_h,
                      "shift_er": sher.robust, "shift_er_h": sher.robust_h, "src": sh.clean, "src_h": sh.clean_h,
                      "n": sh.robust_n})
    ci = [c for c in sh.columns if c.startswith("robust") and c not in ("robust", "robust_p", "robust_n", "robust_h")]
    t = t.join(sh[ci].add_prefix("shift_"))
    t.round(5).to_csv(o / "contrasts.csv")
    runs = runs.assign(pair=runs.dataset.map(S.pair_of), loss=runs.x - runs.y, rel=(runs.x - runs.y) / runs.x)
    runs.loc[runs.rep.astype(str).str.contains("Embedding-4B"), "rep_family"] = "frozen_4b"
    m = runs.groupby(["rep_family", "pair"])[["x", "y", "loss", "rel", "ER"]].mean()
    rows = []
    for f in ("pretrained", "frozen", "frozen_4b", "scratch", "bpe", "sparse"):
        r = {"family": f, **m.loc[f].mean().to_dict(), "n": len(m.loc[f])}
        if f != "sparse":
            for c in ("loss", "ER"):
                d = (m.loc[f][c] - m.loc["sparse"][c]).dropna()
                r[f"d_{c}"], r[f"p_{c}"] = d.mean(), wil(d, "two-sided")
        rows.append(r)
    f = pd.DataFrame(rows).set_index("family")
    for c in ("loss", "ER"):
        k = f[f"p_{c}"].notna()
        f.loc[k, f"h_{c}"] = holm(f.loc[k, f"p_{c}"].values)
    f.round(5).to_csv(o / "families.csv")
    d = (m.loc["frozen_4b"].loss - m.loc["frozen"].loss).dropna()
    print("4B - frozen loss", round(d.mean(), 4), "p", round(wil(d, "two-sided"), 4))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(4).to_string())
    print(f.round(4).to_string())


if __name__ == "__main__":
    main()
