"""Crossover: the advantage of fine-tuned encoders on clean text and under test corruption.

For a fixed list of setups (full training set, no vocabulary cap, mean over seeds), the macro-F1 on each
dataset is compared with fine-tuned RoBERTa-base at each corruption level (rho = 0, 0.1, 0.2).
Test: Wilcoxon signed-rank test paired by dataset, Holm correction over the setups at each level.
Only the datasets with a RoBERTa run are used (20 English datasets).

The same function reads the real-word rows (corruption_kind = "real"), so both corruptions give one table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .article_tables import fmt_p, holm, wilcoxon_p

REF = "RoBERTa-base, fine-tuned"
SETUPS = [
    # (label, rep_family, rep, model, handling, emb_init_std, heads, bpe_vocab)
    (REF, "pretrained", "FacebookAI/roberta-base", "finetune", None, None, None, None),
    ("BERT-base, fine-tuned", "pretrained", "google-bert/bert-base-uncased", "finetune", None, None, None, None),
    ("Qwen3-Embedding-0.6B frozen + LR", "frozen", "Qwen/Qwen3-Embedding-0.6B", "frozen_lr", None, None, None, None),
    ("bge-base frozen + LR", "frozen", "BAAI/bge-base-en-v1.5", "frozen_lr", None, None, None, None),
    ("TF-IDF characters + LR", "sparse", "tfidf_char", "lr", None, None, None, None),
    ("TF-IDF words + LR", "sparse", "tfidf_word", "lr", None, None, None, None),
    ("Word counts + naive Bayes", "sparse", "counts_word", "nb", None, None, None, None),
    ("Word pooling, zero vectors", "scratch", "word", "pool", "zero", 0.02, None, None),
    ("Word KimCNN, zero vectors", "scratch", "word", "cnn", "zero", 0.02, None, None),
    ("Word Transformer, zero vectors", "scratch", "word", "transformer", "zero", 0.02, 4.0, None),
    ("BPE Transformer (8,000)", "bpe", "bpe", "transformer", None, None, 4.0, 8000.0),
]
LEVELS = (0.0, 0.1, 0.2)


def _select(df: pd.DataFrame, s) -> pd.DataFrame:
    label, fam, rep, model, h, init, heads, bv = s
    m = (df.rep_family == fam) & (df.rep == rep) & (df.model == model)
    m &= (df.train_frac == 1.0) & df.vocab_cap.isna()
    if h is not None:
        m &= df.handling == h
    if init is not None:
        m &= np.isclose(df.emb_init_std.astype(float), init)
    if heads is not None:
        m &= df.heads == heads
    if bv is not None:
        m &= df.bpe_vocab == bv
    return df[m]


def per_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Mean macro-F1 over seeds: index (setup, rho), columns datasets."""
    df = df[df.get("status", pd.Series("ok", index=df.index)).fillna("ok") == "ok"]
    parts = []
    for s in SETUPS:
        sub = _select(df, s)
        if len(sub):
            g = sub.groupby(["corruption", "dataset"]).macro_f1.mean().unstack("dataset")
            g.index = pd.MultiIndex.from_product([[s[0]], g.index], names=["setup", "rho"])
            parts.append(g)
    return pd.concat(parts) if parts else pd.DataFrame()


def table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per setup: mean macro-F1, difference from RoBERTa, wins and Holm p at each level."""
    w = per_dataset(df)
    if w.empty or REF not in w.index.get_level_values(0):
        return pd.DataFrame()
    ds = sorted(w.loc[REF].dropna(axis=1, how="any").columns)
    rows = {s[0]: dict(setup=s[0]) for s in SETUPS if s[0] in w.index.get_level_values(0)}
    for rho in LEVELS:
        ref = w.loc[(REF, rho), ds] if (REF, rho) in w.index else None
        if ref is None:
            continue
        ps = {}
        for name in rows:
            if (name, rho) not in w.index:
                continue
            v = w.loc[(name, rho), ds]
            ok = v.notna()
            d = (v - ref)[ok]
            r = rows[name]
            r[f"f1_{rho}"] = float(v[ok].mean())
            if name != REF:
                r[f"diff_{rho}"] = float(d.mean())
                r[f"wins_{rho}"] = f"{int((d > 0).sum())} of {int(ok.sum())}"
                ps[name] = wilcoxon_p(d.values)
        names = list(ps)
        for name, p in zip(names, holm([ps[n] for n in names])):
            rows[name][f"p_{rho}"] = p
    out = pd.DataFrame(list(rows.values()))
    for rho in LEVELS:
        if f"f1_{rho}" in out and "f1_0.0" in out:
            out[f"drop_{rho}"] = out[f"f1_{rho}"] - out["f1_0.0"]
    out["n_datasets"] = len(ds)
    return out


def drop_tests(df: pd.DataFrame, rho: float = 0.2) -> pd.DataFrame:
    """Loss from rho = 0 to rho of each setup minus the loss of RoBERTa, paired by dataset (Holm)."""
    w = per_dataset(df)
    if w.empty or (REF, rho) not in w.index:
        return pd.DataFrame()
    ref = w.loc[(REF, rho)] - w.loc[(REF, 0.0)]
    rows = []
    for s in SETUPS[1:]:
        if (s[0], rho) not in w.index:
            continue
        loss = w.loc[(s[0], rho)] - w.loc[(s[0], 0.0)]
        d = (loss - ref).dropna()
        rows.append(dict(setup=s[0], loss=float(loss[d.index].mean()), loss_roberta=float(ref[d.index].mean()),
                         diff=float(d.mean()), n=len(d), p_raw=wilcoxon_p(d.values)))
    out = pd.DataFrame(rows)
    if len(out):
        out["p"] = holm(out.p_raw.tolist())
        out["p_fmt"] = out.p.map(fmt_p)
    return out


# ---------------------------------------------------------------- forecast of the loss

def forecast_test(df: pd.DataFrame, rho: float = 0.2) -> tuple[pd.DataFrame, dict]:
    """Can the coverage change forecast the loss of a run on a new dataset?

    Leave one dataset out. For each run of the held-out dataset:
      coverage forecast = median per-run slope of its setup group on the other datasets x the run's own
                          change of the coverage axis (share of rare units; fertility for BPE);
      baseline          = median loss of the same setup group on the other datasets (no coverage).
    Mean absolute error per dataset; Wilcoxon signed-rank test over datasets."""
    a = df[df.corruption == 0].set_index("run_key")
    b = df[np.isclose(df.corruption, rho)].set_index("run_key")
    j = a[["dataset", "rep_family", "model", "handling", "emb_init_std", "macro_f1", "under5_rate",
           "fertility"]].join(b[["macro_f1", "under5_rate", "fertility"]], rsuffix="_r", how="inner")
    j["loss"] = j.macro_f1_r - j.macro_f1
    j["dx"] = np.where(j.rep_family == "bpe", j.fertility_r - j.fertility, j.under5_rate_r - j.under5_rate)
    j["s"] = j.loss / j.dx.replace(0, np.nan)
    j["grp"] = (j.rep_family.astype(str) + "|" + j.model.astype(str) + "|" + j.handling.astype(str) + "|"
                + j.emb_init_std.astype(str))
    rows = []
    for ds in sorted(j.dataset.unique()):
        tr, te = j[j.dataset != ds], j[j.dataset == ds]
        f_cov = te.grp.map(tr.groupby("grp").s.median()) * te.dx
        f_base = te.grp.map(tr.groupby("grp").loss.median())
        ok = f_cov.notna() & f_base.notna()
        rows.append(dict(dataset=ds, runs=int(ok.sum()), mae_coverage=float((f_cov - te.loss)[ok].abs().mean()),
                         mae_baseline=float((f_base - te.loss)[ok].abs().mean())))
    r = pd.DataFrame(rows)
    d = r.mae_coverage - r.mae_baseline
    summary = dict(n_datasets=len(r), mae_coverage=float(r.mae_coverage.mean()),
                   mae_baseline=float(r.mae_baseline.mean()), coverage_better=int((d < 0).sum()),
                   p=wilcoxon_p(d.values))
    return r, summary


# ---------------------------------------------------------------- real-word control (I3R)

FAMILY = {"sparse": "Sparse", "scratch": "Word", "bpe": "BPE", "frozen": "Frozen", "pretrained": "Fine-tuned"}


def check_reproduction(real: pd.DataFrame) -> pd.DataFrame:
    """At rho = 0 the re-scored model must give the macro-F1 of the original run."""
    z = real[real.corruption == 0].copy()
    z["abs_diff"] = (z.macro_f1 - pd.to_numeric(z.source_macro_f1, errors="coerce")).abs()
    return (z.groupby("rep_family").abs_diff.agg(["count", "mean", "max"]).reset_index()
            .rename(columns={"count": "runs", "mean": "mean_abs_diff", "max": "max_abs_diff"}))


def _change(df: pd.DataFrame, rho: float = 0.2) -> pd.DataFrame:
    """Per run: change from rho = 0 to rho of macro-F1, share of rare units and fertility."""
    cols = ["macro_f1", "under5_rate", "fertility"]
    a = df[df.corruption == 0].set_index("run_key")[cols + ["dataset", "rep_family"]]
    b = df[np.isclose(df.corruption, rho)].set_index("run_key")[cols]
    j = a.join(b, rsuffix="_r", how="inner")
    out = j[["dataset", "rep_family"]].copy()
    for c in cols:
        out["d_" + c] = j[c + "_r"] - j[c]
    return out


def real_vs_pseudo(pseudo: pd.DataFrame, real: pd.DataFrame, rho: float = 0.2) -> pd.DataFrame:
    """Same runs, same positions: change at rho under real words minus change under pseudo-words.
    Mean per dataset and family, Wilcoxon over datasets, Holm over families (per measure)."""
    keys = set(real.run_key)
    cp = _change(pseudo[pseudo.run_key.isin(keys)], rho)
    cr = _change(real, rho)
    rows = []
    for fam, label in FAMILY.items():
        p = cp[cp.rep_family == fam].groupby("dataset").mean(numeric_only=True)
        r = cr[cr.rep_family == fam].groupby("dataset").mean(numeric_only=True)
        ds = p.index.intersection(r.index)
        if not len(ds):
            continue
        row = dict(family=label, n_datasets=len(ds), runs=int((cr.rep_family == fam).sum()))
        for m in ["d_macro_f1", "d_under5_rate", "d_fertility"]:
            row[m + "_pseudo"] = float(p.loc[ds, m].mean())
            row[m + "_real"] = float(r.loc[ds, m].mean())
            row["p_" + m] = wilcoxon_p((r.loc[ds, m] - p.loc[ds, m]).values)
        rows.append(row)
    out = pd.DataFrame(rows)
    for m in ["d_macro_f1", "d_under5_rate", "d_fertility"]:
        if "p_" + m in out:
            out["p_" + m] = holm(out["p_" + m].tolist())
    return out


def run(df: pd.DataFrame, out: str, results_dir=None) -> list[str]:
    from .article_tables import family_tests, slope_cells
    from .common import Skip, load_results, save_table
    lines = []
    t = table(df)
    if t.empty:
        raise Skip("no RoBERTa rows")
    save_table(t, out, "article_crossover", "Macro-F1 and difference from fine-tuned RoBERTa by corruption "
               "level (Wilcoxon over datasets, Holm per level)")
    dt = drop_tests(df)
    save_table(dt, out, "article_crossover_drop", "Loss at rho = 0.2 minus the loss of RoBERTa (Holm)")
    lines.append("Crossover: %d setups on %d datasets." % (len(t), int(t.n_datasets.iloc[0])))
    fr, fs = forecast_test(df)
    save_table(fr, out, "article_forecast", "Forecast of the loss at rho = 0.2, leave one dataset out: "
               "coverage MAE %.4f, baseline MAE %.4f, coverage better in %d of %d datasets, p = %s"
               % (fs["mae_coverage"], fs["mae_baseline"], fs["coverage_better"], fs["n_datasets"], fmt_p(fs["p"])))
    lines.append("Forecast of the loss: coverage MAE %.4f, baseline %.4f, p = %s."
                 % (fs["mae_coverage"], fs["mae_baseline"], fmt_p(fs["p"])))
    if results_dir is None:
        return lines
    real, info = load_results(results_dir, kind="real")
    if real.empty:
        lines.append("Real-word control: no rows yet.")
        return lines
    real = real[real["is_default_lr"]].reset_index(drop=True)
    save_table(check_reproduction(real), out, "article_realword_reproduction",
               "Re-scored models at rho = 0 against the original runs")
    tr = table(real)
    if not tr.empty:
        save_table(tr, out, "article_realword_crossover", "Crossover under real-word corruption")
        save_table(drop_tests(real), out, "article_realword_crossover_drop",
                   "Real words: loss at rho = 0.2 minus the loss of RoBERTa (Holm)")
    save_table(real_vs_pseudo(df, real), out, "article_realword_vs_pseudo",
               "Change at rho = 0.2: real words against pseudo-words, same runs (Wilcoxon, Holm)")
    try:
        cells = slope_cells(real)
        save_table(cells, out, "article_realword_slope_cells", "Real words: within-run slope per cell")
        for axis, r in family_tests(cells).items():
            save_table(r["families"], out, "article_realword_family_tests_%s" % axis, "Real words: families")
            save_table(r["pairs"], out, "article_realword_family_pairs_%s" % axis, "Real words: pairs")
    except Skip:
        pass
    lines.append("Real-word control: %d runs re-scored." % real.run_key.nunique())
    return lines
