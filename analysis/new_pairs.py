"""Confirmation of the shift result on 24 new domain pairs. All rules were fixed before the runs.

Primary test: the pretrained general encoder loses less macro-F1 under a domain shift than the small Transformer
(one-sided Wilcoxon signed-rank test over pairs, 0.05, no other primary test).
Floor rule: a direction counts only if the small Transformer learned the source task, that is, its mean
development macro-F1 is at least 0.10 above a model that always predicts the largest class.
Secondary tests (Holm over two, one-sided): effective robustness (ER) of the encoder against the small
Transformer, and against the same encoder with random weights.

    python -m analysis.new_pairs --results results --out output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import SOURCE, TARGET, bootstrap_ci, effective_robustness, holm, pair_of, read, wilcoxon_p

FLOOR, ALPHA = 0.10, 0.05


def is_small(d):
    return ((d.rep == "word") & (d.model == "transformer") & (d.handling == "zero") & (d.emb_init_std == 0.02) & (d.heads == 4))


def is_encoder(d):
    return d.rep_family == "pretrained"


def is_random(d):
    return d.rep_family == "random_init"


def majority_f1(counts: dict) -> float:
    """Macro-F1 of a model that always predicts the largest class."""
    p = max(counts.values()) / sum(counts.values())
    return 2 * p / (1 + p) / len(counts)


def loss(d) -> pd.Series:
    """Loss per direction, mean over the seeds."""
    g = d.groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption").reindex(columns=[SOURCE, TARGET])
    return (g[SOURCE] - g[TARGET]).dropna()


def learned(d, majority) -> set:
    dev = d[d.corruption == SOURCE].groupby("dataset").dev_macro_f1.mean()
    return {n for n, v in dev.items() if v >= majority[n] + FLOOR}


def test(name, role, by_direction, keep=None) -> dict:
    x = by_direction.dropna()
    x = x[x.index.isin(keep)] if keep is not None else x
    x = x.groupby(pair_of).mean() if len(x) else x
    if not len(x):
        return dict(role=role, test=name, effect=np.nan, pairs=0, positive=0, p=np.nan)
    lo, hi = bootstrap_ci(x, 10000, 1)
    return dict(role=role, test=name, effect=x.mean(), lo=lo, hi=hi, pairs=len(x), positive=int((x > 0).sum()),
                p=wilcoxon_p(x, "greater"))


def analyse(d, majority) -> pd.DataFrame:
    small, encoder, rand = d[is_small(d)], d[is_encoder(d)], d[is_random(d)]
    er = effective_robustness(d, SOURCE, TARGET)
    er = {k: er[f(er)].groupby("dataset").ER.mean() for k, f in (("small", is_small), ("encoder", is_encoder), ("random", is_random))}
    ok, ok_random, diff = learned(small, majority), learned(rand, majority), loss(small) - loss(encoder)
    rows = [test("Loss: small Transformer minus pretrained encoder", "primary", diff, ok),
            test("ER: pretrained encoder minus small Transformer", "secondary", er["encoder"] - er["small"], ok),
            test("ER: pretrained encoder minus random weights", "secondary", er["encoder"] - er["random"], ok_random),
            test("Loss: random weights minus pretrained encoder", "check", loss(rand) - loss(encoder), ok_random)]
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    t.loc[t.role == "secondary", "p_holm"] = holm(t.p[t.role == "secondary"])
    t["directions_left_out"] = [diff.dropna().index.nunique() - len(ok)] * 2 + [rand.dataset.nunique() - len(ok_random)] * 2
    return t


def per_pair_table(d) -> pd.DataFrame:
    """Table F2: macro-F1 on the source and target test sets, and the two differences, for each pair."""
    er = effective_robustness(d, SOURCE, TARGET)
    t, robust = pd.DataFrame(), {}
    for name, select in (("small", is_small), ("encoder", is_encoder), ("random", is_random)):
        g = d[select(d)].groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption").groupby(pair_of).mean()
        t[f"{name}_source"], t[f"{name}_target"] = g.get(SOURCE), g.get(TARGET)
        robust[name] = er[select(er)].groupby("dataset").ER.mean().groupby(pair_of).mean()
    t["loss_difference"] = (t.small_source - t.small_target) - (t.encoder_source - t.encoder_target)
    t["er_difference"] = robust["encoder"] - robust["small"]
    return t.sort_values("loss_difference", ascending=False).rename_axis("pair").reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/new_pairs", help="for the label counts, if new_pairs_labels.json is not in the results")
    ap.add_argument("--out", default="output")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not list(Path(a.results).glob("new_pairs.jsonl*")):
        print(f"no new_pairs rows in {a.results}: this test is left out")
        return 0
    d = read(a.results, "new_pairs")
    if list(Path(a.results).glob("new_pairs_random.jsonl*")):
        d = pd.concat([d, read(a.results, "new_pairs_random")], ignore_index=True)
    labels = Path(a.results) / "new_pairs_labels.json"
    if labels.is_file():
        counts = json.loads(labels.read_text(encoding="utf-8"))
    else:
        counts = {n: pd.read_json(Path(a.data) / n / "dev.jsonl", lines=True).label.astype(str).value_counts().to_dict()
                  for n in d.dataset.unique()}
    t = analyse(d, {n: majority_f1(c) for n, c in counts.items()})
    t.to_csv(out / "new_pairs_tests.csv", index=False)
    per_pair_table(d).to_csv(out / "new_pairs_by_pair.csv", index=False)
    print(t.round(4).to_string(index=False))
    print("Primary result:", "CONFIRMED" if t.p[0] < ALPHA else "NOT CONFIRMED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
