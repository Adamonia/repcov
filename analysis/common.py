"""Shared helpers: read the result rows, statistical tests, effective robustness."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from statsmodels.stats.multitest import multipletests

SOURCE, TARGET = -1.0, 0.0            # levels of the shift test: source test set, target test set
NO_PRETRAINING = ["sparse", "scratch", "bpe"]   # families that give the expected value of effective robustness
FAMILY = {"sparse": "Sparse", "scratch": "Word", "bpe": "BPE", "frozen": "Frozen", "pretrained": "Fine-tuned"}
NUMERIC = ["train_frac", "seed", "corruption", "macro_f1", "dev_macro_f1", "heads", "vocab_cap", "bpe_vocab",
           "emb_init_std", "under5_rate", "fertility", "trunc_rate"]


# ------------------------------------------------------------------ rows
def read(results, name) -> pd.DataFrame:
    """Rows of <results>/<name>.jsonl or .jsonl.gz. Failed runs are left out."""
    for p in (Path(results) / f"{name}.jsonl", Path(results) / f"{name}.jsonl.gz"):
        if p.is_file():
            with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8") as f:
                d = pd.DataFrame([json.loads(x) for x in f if x.strip()])
            break
    else:
        raise FileNotFoundError(f"{name}.jsonl(.gz) is not in {results}")
    if "status" in d:
        d = d[d.status.fillna("ok") == "ok"]
    for c in NUMERIC:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    keys = [c for c in ("run_key", "corruption") if c in d]
    if len(keys) == 2:
        d = d.drop_duplicates(keys, keep="last")
    return d.reset_index(drop=True)


def read_grid(results) -> pd.DataFrame:
    """The main grid: 22 datasets, all setups, clean text and pseudo-words."""
    return mark_later(pd.concat([read(results, f"grid_{x}") for x in ("sparse", "scratch", "pretrained", "scale")],
                                ignore_index=True))


def read_shift(results) -> pd.DataFrame:
    """The 21 pairs of domains, 40 directed shifts."""
    return mark_later(pd.concat([read(results, x) for x in ("shift", "shift_scale")], ignore_index=True))


def mark_later(d) -> pd.DataFrame:
    """Column `later`: the BPE and subword models at the initial scale 0.02. They were added after the main analysis,
    so the fit of effective robustness and the link over complete setups do not use them."""
    return d.assign(later=(d.rep_family.eq("bpe") | d.rep.eq("word_subword")) & d.emb_init_std.eq(0.02))


def pair_of(shift_name) -> str:
    """'news__a__to__b' -> 'news'. The pair of domains is the unit of every shift test."""
    return str(shift_name).split("__")[0]


# ------------------------------------------------------------------ tests
def wilcoxon_p(d, alternative="two-sided") -> float:
    """Wilcoxon signed-rank test of the differences d against zero."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan
    return 1.0 if np.all(d == 0) else float(stats.wilcoxon(d, alternative=alternative).pvalue)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out, ok = np.full(len(p), np.nan), np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def bootstrap_ci(v, n=2000, seed=0) -> tuple[float, float]:
    """95 % bootstrap interval of the mean."""
    v = np.asarray(v, float)
    m = np.random.default_rng(seed).choice(v, (n, len(v))).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def spearman(x, y, n=10000, seed=0) -> tuple[float, float]:
    """Spearman correlation and its one-sided permutation p-value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    null = np.array([stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(n)])
    return float(r), float((1 + np.sum(null >= r - 1e-12)) / (n + 1))


# ------------------------------------------------------------------ effective robustness
def effective_robustness(d, clean, hard) -> pd.DataFrame:
    """One row per run: x = macro-F1 at level `clean`, y = macro-F1 at level `hard`, ER = y - expected y.

    The expected y comes from a line on the logit scale, fitted per dataset on the models without pretraining."""
    x = d[d.corruption == clean].set_index("run_key").macro_f1.rename("x")
    y = d[d.corruption == hard].set_index("run_key").rename(columns={"macro_f1": "y"})
    r = y.join(x, how="inner").reset_index()
    lx, ly = logit(r.x.clip(0.001, 0.999)), logit(r.y.clip(0.001, 0.999))
    in_fit = r.rep_family.isin(NO_PRETRAINING) & ~(r.later.eq(True) if "later" in r else False)
    r["ER"] = np.nan
    for _, i in r.groupby("dataset").groups.items():
        b = i[in_fit[i]]
        if len(b) >= 3 and lx[b].std() > 1e-9:
            slope, intercept = np.polyfit(lx[b], ly[b], 1)
            r.loc[i, "ER"] = r.y[i] - expit(intercept + slope * lx[i])
    return r


def as_levels(r) -> pd.DataFrame:
    """ER rows in the shape that contrasts.effect reads: ER at the hard level, zero at the clean level."""
    r = r.dropna(subset=["ER"])
    return pd.concat([r.assign(macro_f1=0.0, corruption=0.0), r.assign(macro_f1=r.ER, corruption=0.2)], ignore_index=True)
