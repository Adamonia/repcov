"""What makes a representation better (PROTOCOL item 15): one design choice at a time.

Each contrast compares two setups that differ in ONE choice (pretraining, input unit, handling of unknown
words, embedding scale, architecture, vocabulary size). Full training set. Setups are paired by dataset (and
by every other design setting when both setups come from the same grid block); seeds are averaged.

For each contrast, per dataset: the difference B - A in macro-F1 on clean text (rho = 0), at rho = 0.2,
and the difference in loss (rho = 0 minus rho = 0.2; positive = B loses less, i.e. B is more robust).
Mean over datasets, 95 % bootstrap interval over datasets, Wilcoxon signed-rank test over datasets, Holm
correction over all contrasts of one column. The robustness column is repeated with the real-word control
(item 10 c), which has one run per cell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .article_tables import holm, wilcoxon_p

DES = ["rep_family", "rep", "model", "handling", "emb_init_std", "bpe_vocab", "vocab_cap", "heads", "dataset",
       "corruption"]

W0 = dict(rep_family="scratch", rep="word", vocab_cap="nan")
# (label, A, B, matched factor or None). A and B: filters on the design columns. With a matched factor, the
# pairs also agree on every other design column.
CONTRASTS = [
    ("Pretrained encoder (fine-tuned) vs Transformer from scratch",
     dict(**W0, model="transformer", handling="zero", emb_init_std="0.02", heads="4.0"),
     dict(rep_family="pretrained", model="finetune"), None),
    ("Fine-tuned encoder vs frozen Qwen3-Embedding + LR",
     dict(rep_family="frozen", rep="Qwen/Qwen3-Embedding-0.6B"), dict(rep_family="pretrained", model="finetune"), None),
    ("BPE (8,000) vs words, pooling",
     dict(**W0, model="pool", handling="zero", emb_init_std="1.0"),
     dict(rep_family="bpe", model="pool", bpe_vocab="8000.0"), None),
    ("BPE (8,000) vs words, Transformer",
     dict(**W0, model="transformer", handling="zero", emb_init_std="1.0", heads="4.0"),
     dict(rep_family="bpe", model="transformer", bpe_vocab="8000.0"), None),
    ("BPE vocabulary 1,000 vs 8,000", dict(rep_family="bpe", bpe_vocab="8000.0"),
     dict(rep_family="bpe", bpe_vocab="1000.0"), "bpe_vocab"),
    ("BPE vocabulary 32,000 vs 8,000", dict(rep_family="bpe", bpe_vocab="8000.0"),
     dict(rep_family="bpe", bpe_vocab="32000.0"), "bpe_vocab"),
    ("TF-IDF characters vs TF-IDF words (LR)", dict(rep_family="sparse", rep="tfidf_word"),
     dict(rep_family="sparse", rep="tfidf_char"), None),
    ("TF-IDF words + LR vs word counts + naive Bayes", dict(rep_family="sparse", rep="counts_word"),
     dict(rep_family="sparse", rep="tfidf_word"), None),
    ("Unknown words built from subwords vs zero vector", dict(**W0, handling="zero"),
     dict(rep_family="scratch", rep="word_subword"), None),
    ("Unknown words: one trained vector vs zero vector", dict(**W0, handling="zero"),
     dict(**W0, handling="unk_trained"), "handling"),
    ("Unknown words: random vectors vs zero vector", dict(**W0, handling="zero"),
     dict(**W0, handling="random_rows"), "handling"),
    ("Unknown words: one untrained vector vs zero vector", dict(**W0, handling="zero"),
     dict(**W0, handling="unk_untrained"), "handling"),
    ("Embedding scale 0.02 vs 1.0", dict(**W0, emb_init_std="1.0"), dict(**W0, emb_init_std="0.02"),
     "emb_init_std"),
    ("CNN vs pooling (words)", dict(**W0, model="pool"), dict(**W0, model="cnn"), "model"),
    ("Transformer vs pooling (words)", dict(**W0, model="pool"), dict(**W0, model="transformer", heads="4.0"),
     None),
]
CAPS = [("Word vocabulary cap 2,000 vs no cap", "2000.0"), ("Word vocabulary cap 10,000 vs no cap", "10000.0")]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in ("handling", "emb_init_std", "bpe_vocab", "vocab_cap", "heads", "rep"):
        d[c] = d[c].astype(object).where(d[c].notna(), "nan").astype(str)
    return d[d.train_frac == 1.0]


def _sel(d, spec):
    m = np.ones(len(d), bool)
    for k, v in spec.items():
        m &= (d[k] == v).values
    return d[m]


def diffs(d: pd.DataFrame, a: dict, b: dict, factor=None) -> pd.DataFrame:
    """Per (pair, corruption): macro-F1 of B minus macro-F1 of A. Columns: dataset, corruption, diff."""
    if factor:
        keys = [c for c in DES if c != factor]
        both = pd.concat([_sel(d, a), _sel(d, b)])
        g = both.groupby(keys + [factor]).macro_f1.mean().unstack(factor)
        va, vb = a[factor], b[factor]
        if va not in g or vb not in g:
            return pd.DataFrame(columns=["dataset", "corruption", "diff"])
        g = g[[va, vb]].dropna()
        out = (g[vb] - g[va]).rename("diff").reset_index()
    else:
        ka = _sel(d, a).groupby(["dataset", "corruption"]).macro_f1.mean()
        kb = _sel(d, b).groupby(["dataset", "corruption"]).macro_f1.mean()
        x = pd.concat([ka, kb], axis=1, keys=["a", "b"]).dropna()
        out = (x.b - x.a).rename("diff").reset_index()
    return out


def _boot(v, n=2000):
    rng = np.random.default_rng(0)
    v = np.asarray(v, float)
    m = rng.choice(v, (n, len(v))).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def summarise(x: pd.DataFrame) -> dict:
    out = {}
    if x.empty:
        return out
    per = x.groupby(["dataset", "corruption"])["diff"].mean().unstack("corruption")
    cols = {"clean": per.get(0.0), "rho02": per.get(0.2)}
    if 0.0 in per and 0.2 in per:
        cols["robust"] = (per[0.2] - per[0.0]).dropna()
    for k, v in cols.items():
        if v is None or v.dropna().empty:
            continue
        v = v.dropna()
        lo, hi = _boot(v)
        out.update({k: v.mean(), f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_p": wilcoxon_p(v.values), f"{k}_n": len(v)})
    return out


def items() -> list:
    """All 17 contrasts: (label, A, B, matched factor or None)."""
    out = list(CONTRASTS)
    for label, cap in CAPS:
        out.append((label, dict(rep_family="scratch", rep="word", vocab_cap="nan"),
                    dict(rep_family="scratch", rep="word", vocab_cap=cap), "vocab_cap"))
    return out


def contrast_table(pseudo: pd.DataFrame, real: pd.DataFrame | None = None) -> pd.DataFrame:
    d, r = _prep(pseudo), (_prep(real) if real is not None and len(real) else None)
    rows = []
    for label, a, b, factor in items():
        row = {"contrast": label, **summarise(diffs(d, a, b, factor))}
        if r is not None:
            rr = summarise(diffs(r, a, b, None if factor in ("handling", "emb_init_std", "model", "vocab_cap") else factor))
            row.update({f"real_{k}": v for k, v in rr.items() if k.startswith("robust")})
        rows.append(row)
    t = pd.DataFrame(rows)
    for c in ("clean", "rho02", "robust", "real_robust"):
        if f"{c}_p" in t:
            t[f"{c}_p_holm"] = holm(t[f"{c}_p"].values)
    return t


def article_table(t: pd.DataFrame) -> pd.DataFrame:
    """Rounded table for the article: effect [95 % CI] and Holm p for each column."""
    def cell(row, k):
        if pd.isna(row.get(k)):
            return ""
        return f"{row[k]:+.3f} [{row[k + '_lo']:+.3f}, {row[k + '_hi']:+.3f}]"

    from .article_tables import fmt_p
    out = pd.DataFrame({
        "Contrast (B vs A)": t.contrast,
        "Δ macro-F1, clean": [cell(r, "clean") for _, r in t.iterrows()],
        "p (clean)": [fmt_p(p) if pd.notna(p) else "" for p in t.get("clean_p_holm", pd.Series(np.nan, index=t.index))],
        "Δ macro-F1, ρ = 0.2": [cell(r, "rho02") for _, r in t.iterrows()],
        "p (ρ = 0.2)": [fmt_p(p) if pd.notna(p) else "" for p in t.get("rho02_p_holm", pd.Series(np.nan, index=t.index))],
        "Δ robustness, pseudo-words": [cell(r, "robust") for _, r in t.iterrows()],
        "p (pseudo)": [fmt_p(p) if pd.notna(p) else "" for p in t.get("robust_p_holm", pd.Series(np.nan, index=t.index))],
        "Δ robustness, real words": [cell(r, "real_robust") for _, r in t.iterrows()],
        "p (real)": [fmt_p(p) if pd.notna(p) else "" for p in t.get("real_robust_p_holm", pd.Series(np.nan, index=t.index))],
    })
    return out


def run(out_dir, results) -> list[str]:
    from pathlib import Path
    from .common import load_results
    pseudo, _ = load_results(results)
    real, _ = load_results(results, kind="real")
    t = contrast_table(pseudo, real)
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    t.round(5).to_csv(o / "factors_full.csv", index=False)
    a = article_table(t)
    a.to_csv(o / "article_factors.csv", index=False)
    return [f"{len(t)} contrasts; written article_factors.csv and factors_full.csv"]
