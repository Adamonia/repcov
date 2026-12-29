"""One name per setup, and the scores of complete setups on the three dimensions of quality."""
from __future__ import annotations

import pandas as pd

from .common import SOURCE, TARGET, effective_robustness, pair_of

GENERAL = ("FacebookAI/roberta-base", "FacebookAI/xlm-roberta-base")   # general encoder: English and code, Polish
NEWER = {"random:": "Encoder from random weights", "ModernBERT": "ModernBERT-base",
         "deberta": "DeBERTa-v3-base (mDeBERTa for Polish)", "Qwen3-0.6B": "Qwen3-0.6B fine-tuned"}
SPARSE = {"tfidf_word": "TF-IDF words + LR", "tfidf_char": "TF-IDF characters + LR", "counts_word": "Word counts + NB"}


def name(r) -> str | None:
    """Name of the setup of a row; None for the models that the setup comparison leaves out."""
    f, rep = r.rep_family, str(r.rep)
    if "Embedding-4B" in rep:
        return None
    if f == "sparse":
        return SPARSE[rep]
    if f == "frozen":
        return "Frozen Qwen3-0.6B" if "Qwen3" in rep else "Frozen base embedder"
    if f in ("pretrained", "random_init"):
        if rep in GENERAL:
            return "Fine-tuned encoder"
        return next((v for k, v in NEWER.items() if k in rep), None)
    parts = [rep, r.model] + ([f"h{r.heads:.0f}"] if r.model == "transformer" and pd.notna(r.heads) else [])
    if f == "bpe":
        return " ".join(parts + [f"{r.bpe_vocab:.0f}"] + ([f"s{r.emb_init_std:g}"] if pd.notna(r.emb_init_std) else []))
    parts += [str(r.handling)] + ([f"s{r.emb_init_std:g}"] if pd.notna(r.emb_init_std) else [])
    return " ".join(parts + ([f"cap{r.vocab_cap:.0f}"] if pd.notna(r.vocab_cap) else []))


def with_setup(d) -> pd.DataFrame:
    d = d.assign(setup=[name(r) for r in d.itertuples()])
    return d[d.setup.notna()]


def by_level(d) -> pd.DataFrame:
    """Mean macro-F1 over seeds: one row per setup and dataset, one column per level."""
    return d.groupby(["setup", "rep_family", "dataset", "corruption"]).macro_f1.mean().unstack("corruption")


def over_pairs(x) -> pd.Series:
    """Mean over the directions of a pair, then over the pairs."""
    x = x.reset_index(name="v")
    return x.assign(pair=x.dataset.map(pair_of)).groupby(["setup", "pair"]).v.mean().groupby("setup").mean()


def scores(grid, shift) -> pd.DataFrame:
    """Per setup: clean macro-F1, loss with 20 % unseen words and loss under a domain shift."""
    g = by_level(with_setup(grid[grid.train_frac == 1.0])).dropna(subset=[0.0, 0.2])
    s = by_level(with_setup(shift)).dropna(subset=[SOURCE, TARGET])
    return pd.DataFrame({"clean": g[0.0].groupby("setup").mean(), "loss_unseen": (g[0.0] - g[0.2]).groupby("setup").mean(),
                         "loss_shift": over_pairs(s[SOURCE] - s[TARGET])}).dropna()


def er_scores(grid, shift) -> pd.DataFrame:
    """Per setup: effective robustness to unseen words and to a domain shift."""
    big = lambda d: d[~d.rep.astype(str).str.contains("Embedding-4B")]
    g = with_setup(effective_robustness(big(grid[grid.train_frac == 1.0]), 0.0, 0.2).dropna(subset=["ER"]))
    s = with_setup(effective_robustness(big(shift), SOURCE, TARGET).dropna(subset=["ER"]))
    return pd.DataFrame({"er_unseen": g.groupby(["setup", "dataset"]).ER.mean().groupby("setup").mean(),
                         "er_shift": over_pairs(s.groupby(["setup", "dataset"]).ER.mean())}).dropna()
