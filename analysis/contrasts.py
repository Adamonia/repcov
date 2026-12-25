"""The 17 design choices. Each contrast compares two setups, A and B, that differ in ONE choice.

Setups are paired by dataset, and by every other design setting when both setups come from the same part of
the grid. Seeds are averaged. Positive effect = B is better.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import SOURCE, TARGET, bootstrap_ci, holm, pair_of, wilcoxon_p

DESIGN = ["rep_family", "rep", "model", "handling", "emb_init_std", "bpe_vocab", "vocab_cap", "heads", "dataset",
          "corruption"]
WORD = dict(rep_family="scratch", rep="word", vocab_cap="nan")
TRANSFORMER = dict(**WORD, model="transformer", heads="4.0")
SMALL_TRANSFORMER = dict(**TRANSFORMER, handling="zero", emb_init_std="0.02")
ENCODER = dict(rep_family="pretrained", model="finetune")
BPE_8K = dict(rep_family="bpe", bpe_vocab="8000.0")
TFIDF = dict(rep_family="sparse", rep="tfidf_word")

# (name in the article "B vs A", A, B, matched factor or None). With a matched factor, the paired setups agree
# on every other design column.
CONTRASTS = [
    ("Pretrained encoder, fine-tuned vs small Transformer", SMALL_TRANSFORMER, ENCODER, None),
    ("Pretrained encoder, fine-tuned vs frozen Qwen3", dict(rep_family="frozen", rep="Qwen/Qwen3-Embedding-0.6B"),
     ENCODER, None),
    ("BPE 8k vs words, pooling", dict(**WORD, model="pool", handling="zero", emb_init_std="1.0"),
     dict(**BPE_8K, model="pool"), None),
    ("BPE 8k vs words, Transformer", dict(**TRANSFORMER, handling="zero", emb_init_std="1.0"),
     dict(**BPE_8K, model="transformer"), None),
    ("BPE 1k vs 8k", BPE_8K, dict(rep_family="bpe", bpe_vocab="1000.0"), "bpe_vocab"),
    ("BPE 32k vs 8k", BPE_8K, dict(rep_family="bpe", bpe_vocab="32000.0"), "bpe_vocab"),
    ("TF-IDF characters vs words", TFIDF, dict(rep_family="sparse", rep="tfidf_char"), None),
    ("TF-IDF words + LR vs counts + NB", dict(rep_family="sparse", rep="counts_word"), TFIDF, None),
    ("Subword composition vs zero", dict(**WORD, handling="zero"), dict(rep_family="scratch", rep="word_subword"), None),
    ("Trained UNK vs zero", dict(**WORD, handling="zero"), dict(**WORD, handling="unk_trained"), "handling"),
    ("Random rows vs zero", dict(**WORD, handling="zero"), dict(**WORD, handling="random_rows"), "handling"),
    ("Untrained UNK vs zero", dict(**WORD, handling="zero"), dict(**WORD, handling="unk_untrained"), "handling"),
    ("Embedding scale 0.02 vs 1.0", dict(**WORD, emb_init_std="1.0"), dict(**WORD, emb_init_std="0.02"), "emb_init_std"),
    ("CNN vs pooling", dict(**WORD, model="pool"), dict(**WORD, model="cnn"), "model"),
    ("Transformer vs pooling", dict(**WORD, model="pool"), TRANSFORMER, None),
    ("Vocabulary cap 2,000 vs no cap", WORD, dict(WORD, vocab_cap="2000.0"), "vocab_cap"),
    ("Vocabulary cap 10,000 vs no cap", WORD, dict(WORD, vocab_cap="10000.0"), "vocab_cap"),
]


def prepare(d) -> pd.DataFrame:
    """Full training set only; design columns as text, so that an empty column can be compared ('nan')."""
    d = d[d.train_frac == 1.0].copy()
    for c in ("handling", "emb_init_std", "bpe_vocab", "vocab_cap", "heads", "rep"):
        d[c] = d[c].astype(object).where(d[c].notna(), "nan").astype(str)
    return d


def shift_levels(d) -> pd.DataFrame:
    """The source test set takes the place of the clean text, and the target test set that of the corrupted text."""
    return d[d.corruption.isin([SOURCE, TARGET])].assign(corruption=lambda x: x.corruption.map({SOURCE: 0.0, TARGET: 0.2}))


def select(d, spec):
    keep = np.ones(len(d), bool)
    for k, v in spec.items():
        keep &= (d[k] == v).values
    return d[keep]


def differences(d, a, b, factor=None) -> pd.DataFrame:
    """Macro-F1 of B minus macro-F1 of A. Columns: dataset, corruption, diff."""
    A, B = select(d, a), select(d, b)
    if factor:
        keys = [c for c in DESIGN if c != factor]
        g = pd.concat([A, B]).groupby(keys + [factor]).macro_f1.mean().unstack(factor)[[a[factor], b[factor]]].dropna()
        return (g[b[factor]] - g[a[factor]]).rename("diff").reset_index()
    ab = [x.groupby(["dataset", "corruption"]).macro_f1.mean() for x in (A, B)]
    return (ab[1] - ab[0]).dropna().rename("diff").reset_index()


def per_unit(d, contrast, pairs=False) -> pd.DataFrame:
    """Effect of one contrast per dataset, or per pair of domains: on clean text and on the loss."""
    x = differences(d, *contrast[1:])
    if pairs:
        x["dataset"] = x.dataset.map(pair_of)
    w = x.groupby(["dataset", "corruption"])["diff"].mean().unstack("corruption")
    return pd.DataFrame({"clean": w[0.0], "loss": (w[0.2] - w[0.0])})


def contrast_table(d, pairs=False) -> pd.DataFrame:
    """Clean effect and loss effect (loss of A minus loss of B) of the 17 contrasts, with Holm-corrected p."""
    d, rows = prepare(d), []
    for c in CONTRASTS:
        u, row = per_unit(d, c, pairs), {"contrast": c[0]}
        for k in ("clean", "loss"):
            v = u[k].dropna()
            lo, hi = bootstrap_ci(v)
            row.update({k: v.mean(), f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_p": wilcoxon_p(v), "n": len(v)})
        rows.append(row)
    t = pd.DataFrame(rows).set_index("contrast")
    for k in ("clean", "loss"):
        t[f"{k}_p"] = holm(t[f"{k}_p"])
    return t
