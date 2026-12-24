"""Confirmation of the shift result on 24 new domain pairs (PROTOCOL item 19). All rules were fixed before the runs.

Primary test: the pretrained general encoder loses less macro-F1 under a domain shift than the small Transformer
(one-sided Wilcoxon signed-rank test over pairs, 0.05, no other primary test).
Floor rule: a direction counts only if the small Transformer learned the source task, that is, its mean development
macro-F1 is at least 0.10 above a model that always predicts the largest class.
Secondary tests (Holm over two, one-sided): effective robustness (ER) of the encoder against the small Transformer,
and against the same encoder with random weights.

    python -m analysis.stage_e --results results --data data/shift_e --out analysis/out_stage_e
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .article_tables import holm
from .common import load_results
from .review import er_runs
from .shift import pair_of

FLOOR, ALPHA = 0.10, 0.05
BASE = ["sparse", "scratch", "bpe"]


def is_small(d):
    return ((d.rep_family == "scratch") & (d.rep == "word") & (d.model == "transformer") & (d.handling == "zero")
            & (pd.to_numeric(d.emb_init_std) == 0.02) & (pd.to_numeric(d.heads) == 4))


def is_encoder(d):
    return d.rep_family == "pretrained"


def is_random(d):
    return d.rep_family == "random_init"


def majority_f1(labels) -> float:
    c = collections.Counter(labels)
    p = max(c.values()) / sum(c.values())
    return 2 * p / (1 + p) / len(c)


def dev_majority(data_root, names) -> dict:
    out = {}
    for n in names:
        with open(Path(data_root) / n / "dev.jsonl", encoding="utf-8") as f:
            out[n] = majority_f1([json.loads(x)["label"] for x in f if x.strip()])
    return out


def per_direction(df, value="loss"):
    """Mean over seeds for each directed shift."""
    if not len(df):
        return pd.Series(dtype=float)
    if value == "loss":
        g = df.groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption")
        return (g[-1.0] - g[0.0]).dropna()
    return df.groupby("dataset")[value].mean().dropna()


def learned(df, major):
    """Directed shifts where the mean development macro-F1 is at least FLOOR above the largest-class model."""
    dev = df[df.corruption == -1.0].groupby("dataset").dev_macro_f1.mean()
    return {n for n, v in dev.items() if v >= major[n] + FLOOR}


def by_pair(x: pd.Series) -> pd.Series:
    if not len(x):
        return pd.Series(dtype=float)
    return x.groupby([pair_of(n) for n in x.index]).mean()


def test(x: pd.Series) -> dict:
    x = x.dropna()
    if not len(x):
        return dict(effect=np.nan, lo=np.nan, hi=np.nan, pairs=0, positive=0, p=np.nan)
    p = float(wilcoxon(x, alternative="greater").pvalue) if len(x) > 1 and (x != 0).any() else np.nan
    b = np.random.default_rng(1).choice(x.to_numpy(), (10000, len(x))).mean(1)
    return dict(effect=x.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), pairs=len(x), positive=int((x > 0).sum()), p=p)


def analyse(df, major):
    small, enc, rnd = df[is_small(df)], df[is_encoder(df)], df[is_random(df)]
    ok = learned(small, major)
    diff = (per_direction(small) - per_direction(enc)).dropna()
    rows = [dict(role="PRIMARY", test="Loss: small Transformer minus pretrained encoder", **test(by_pair(diff[diff.index.isin(ok)])))]
    er, _ = er_runs(df[df.corruption.isin([-1.0, 0.0])], -1.0, 0.0, "dataset", BASE)
    e_small, e_enc, e_rnd = (per_direction(er[f(er)], "ER") for f in (is_small, is_encoder, is_random))
    d1 = (e_enc - e_small).dropna()
    rows.append(dict(role="secondary", test="ER: pretrained encoder minus small Transformer", **test(by_pair(d1[d1.index.isin(ok)]))))
    ok_r = learned(rnd, major) if len(rnd) else set()
    d2 = (e_enc - e_rnd).dropna()
    rows.append(dict(role="secondary", test="ER: pretrained encoder minus random weights", **test(by_pair(d2[d2.index.isin(ok_r)]))))
    h = holm([r["p"] for r in rows[1:]])
    rows[1]["p_holm"], rows[2]["p_holm"] = h[0], h[1]
    rows.append(dict(role="check", test="Loss, all directions (no floor rule)", **test(by_pair(diff))))
    rows.append(dict(role="check", test="ER against small Transformer, all directions", **test(by_pair(d1))))
    if len(rnd):
        d3 = (per_direction(rnd) - per_direction(enc)).dropna()
        rows.append(dict(role="check", test="Loss: random weights minus pretrained encoder", **test(by_pair(d3[d3.index.isin(ok_r)]))))
    t = pd.DataFrame(rows)
    left_out = sorted(set(diff.index) - ok)
    return t, dict(directions=len(diff), left_out=left_out, random_left_out=sorted(set(d2.index) - ok_r)), by_pair(diff)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/shift_e")
    ap.add_argument("--out", default="analysis/out_stage_e")
    a = ap.parse_args(argv)
    r, o = Path(a.results), Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load_results(str(r / f))[0] for f in ("runs_stage_e.jsonl", "runs_stage_e_random.jsonl") if (r / f).is_file()],
                   ignore_index=True)
    df["corruption"] = pd.to_numeric(df.corruption)
    t, info, per = analyse(df, dev_majority(a.data, sorted(df.dataset.unique())))
    t.to_csv(o / "tests.csv", index=False)
    per.to_csv(o / "loss_difference_per_pair.csv")
    p = t.loc[0, "p"]
    lines = ["# New domain pairs (PROTOCOL item 19)", "", t.round(4).to_string(index=False), "",
             f"Directions: {info['directions']}. Left out by the floor rule: {info['left_out'] or 'none'}.",
             f"Random weights, left out by the floor rule: {info['random_left_out'] or 'none'}.", "",
             "Primary result: " + ("CONFIRMED" if p < ALPHA else "NOT CONFIRMED") + f" (p = {p:.4f})."]
    (o / "stage_e.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
