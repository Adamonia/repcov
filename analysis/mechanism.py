"""Mechanism table (article Section 5.9): how inserted words change fine-tuned encoders.

Reads results/mechanism.jsonl (repcov.mechanism). Per run and version: loss of macro-F1 against the clean
text, flip rate, cosine distance of the final [CLS] vector, and [CLS] attention on the inserted pieces
(absolute, and divided by the share of these pieces). Values are averaged per dataset (over its runs).
Tests: Wilcoxon signed-rank test paired by dataset, Holm correction over the measures of one comparison.
Comparisons: real words against pseudo-words; whole real words (one piece) against split real words
(three or more pieces).
"""
from __future__ import annotations

import json
import os

import pandas as pd

from .article_tables import holm, wilcoxon_p

MEASURES = ["loss", "flip_rate", "cls_cos_dist", "att_inserted", "att_ratio", "piece_share"]
VERSIONS = ["pseudo", "real", "real_whole", "real_split"]
PAIRS = [("real", "pseudo"), ("real_whole", "real_split")]


def load(results_dir: str) -> pd.DataFrame:
    p = os.path.join(results_dir, "mechanism.jsonl")
    if not os.path.isfile(p):
        return pd.DataFrame()
    d = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])
    d = d.drop_duplicates(["source_run_key", "version"], keep="last")
    clean = d[d.version == "clean"].set_index("source_run_key").macro_f1
    d["loss"] = d.macro_f1 - d.source_run_key.map(clean)
    return d[d.version != "clean"]


def per_dataset(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(["dataset", "version"])[MEASURES].mean().reset_index()


def summary(d: pd.DataFrame) -> pd.DataFrame:
    """Mean over datasets per version, and n datasets."""
    g = per_dataset(d)
    out = g.groupby("version")[MEASURES].mean()
    out["n_datasets"] = g.groupby("version").dataset.nunique()
    out["runs"] = d.groupby("version").source_run_key.nunique()
    return out.reindex([v for v in VERSIONS if v in out.index]).reset_index()


def tests(d: pd.DataFrame) -> pd.DataFrame:
    g = per_dataset(d)
    rows = []
    for a, b in PAIRS:
        wa = g[g.version == a].set_index("dataset")
        wb = g[g.version == b].set_index("dataset")
        ds = wa.index.intersection(wb.index)
        if not len(ds):
            continue
        ps = [wilcoxon_p((wa.loc[ds, m] - wb.loc[ds, m]).dropna().values) for m in MEASURES]
        for m, p_raw, p in zip(MEASURES, ps, holm(ps)):
            rows.append(dict(comparison=f"{a} vs {b}", measure=m, n_datasets=len(ds),
                             mean_a=float(wa.loc[ds, m].mean()), mean_b=float(wb.loc[ds, m].mean()),
                             diff=float((wa.loc[ds, m] - wb.loc[ds, m]).mean()), p_raw=p_raw, p=p))
    return pd.DataFrame(rows)


def run(out: str, results_dir: str) -> list[str]:
    from .common import Skip, save_table
    d = load(results_dir)
    if d.empty:
        raise Skip("no mechanism.jsonl")
    save_table(summary(d), out, "article_mechanism", "Fine-tuned encoders at rho = 0.2: loss, flips, [CLS] "
               "shift and attention on inserted pieces, mean over datasets")
    t = tests(d)
    save_table(t, out, "article_mechanism_tests", "Wilcoxon over datasets, Holm over measures per comparison")
    from scipy import stats
    g = per_dataset(d)
    r, p = stats.spearmanr(g.cls_cos_dist, g.loss)
    return ["Mechanism: %d runs on %d datasets." % (d.source_run_key.nunique(), d.dataset.nunique()),
            "Spearman correlation of [CLS] shift and loss over datasets and versions: %.2f (p = %.2g)." % (r, p)]
