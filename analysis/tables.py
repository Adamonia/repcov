"""Tables 5 to 11 of the article, and the numbers that Section 5 quotes in the text.

    python -m analysis.tables --results results --out output

Each function makes one table and returns it. Every difference has a p-value; positive = the first-named or
B setup is better, as in the article.
"""
from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from . import contrasts as C
from . import setups as S
from .common import (FAMILY, SOURCE, TARGET, as_levels, effective_robustness, holm, pair_of, read, read_grid,
                     read_shift, spearman, wilcoxon_p)

ADDED_8 = {"spam", "toxicity", "hate", "nli_fic_gov", "nli_tel_trav", "sentiment_apps", "news_topic", "news_time"}
CORPORA = {"amazon": "amazon", "ng": "newsgroups", "reviews_pl": "polish", "nli": "mnli", "news": "huffpost"}
HANDLING = {"zero": "Zero vectors", "subword_compose": "Subword composition", "random_rows": "Random rows",
            "unk_untrained": "Untrained UNK", "unk_trained": "Trained UNK"}
MARGIN = 0.01   # equivalence margin in macro-F1


class Data:
    """All result rows, read once."""

    def __init__(self, results):
        self.results = results
        self.grid = read_grid(results)
        self.shift = read_shift(results)
        self.newer, self.newer_shift = read(results, "newer_models_grid"), read(results, "newer_models_shift")
        self.full = self.grid[self.grid.train_frac == 1.0]


def added(d):
    return d.dataset.map(pair_of).isin(ADDED_8)


# ------------------------------------------------------------------ Section 5.1
def table_05_contrasts(x: Data):
    """Effect of the 17 design choices on the three dimensions (loss and effective robustness, ER)."""
    unseen, shift = C.contrast_table(x.grid), C.contrast_table(C.shift_levels(x.shift), pairs=True)
    er_unseen = C.contrast_table(as_levels(effective_robustness(x.full, 0.0, 0.2)))
    er_shift = C.contrast_table(as_levels(effective_robustness(x.shift, SOURCE, TARGET)), pairs=True)
    t = unseen[["clean", "clean_lo", "clean_hi", "clean_p"]].copy()
    for name, s in (("unseen_loss", unseen), ("unseen_er", er_unseen), ("shift_loss", shift), ("shift_er", er_shift)):
        t[name], t[f"{name}_lo"], t[f"{name}_hi"], t[f"{name}_p"] = s.loss, s.loss_lo, s.loss_hi, s.loss_p
    return t.reset_index()


def table_c2_scales(x: Data):
    """Effects at each initial scale alone, and effect of the scale in each type of model (p not corrected)."""
    combined = ("BPE 8k vs words, pooling", "BPE 8k vs words, Transformer", "BPE 1k vs 8k", "BPE 32k vs 8k",
                "Subword composition vs zero", "CNN vs pooling", "Transformer vs pooling")
    choice = {c[0]: c for c in C.CONTRASTS}
    todo = [(n, s, (n, dict(choice[n][1], emb_init_std=s), dict(choice[n][2], emb_init_std=s), choice[n][3]))
            for n in combined for s in ("0.02", "1.0")]
    for label, unit in (("word", C.WORD), ("BPE", dict(rep_family="bpe"))):
        for m in ("pool", "cnn", "transformer") if label == "word" else ("pool", "transformer"):
            a, b = (dict(unit, model=m, emb_init_std=s) for s in ("1.0", "0.02"))
            todo.append((f"0.02 vs 1.0, {label} {m}", "both", ("", a, b, ("emb_init_std",))))
    grid, shift, rows = C.prepare(x.grid), C.prepare(C.shift_levels(x.shift)), []
    for name, scale, c in todo:
        u, v = C.per_unit(grid, c), C.per_unit(shift, c, pairs=True)
        rows.append(dict(contrast=name, scale=scale, clean=u.clean.mean(), clean_p=wilcoxon_p(u.clean),
                         unseen_loss=u.loss.mean(), unseen_loss_p=wilcoxon_p(u.loss),
                         shift_loss=v.loss.mean(), shift_loss_p=wilcoxon_p(v.loss)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Section 5.2
def ranks(x: Data):
    """Mean rank of each setup on clean text, on the largest complete block of datasets and setups (Fig. 4)."""
    d = x.full[x.full.corruption == 0.0]
    cols = ["rep", "model", "handling", "heads", "bpe_vocab", "vocab_cap", "emb_init_std"]
    d = d.assign(setup=d[cols].astype(object).where(d[cols].notna(), "").astype(str).agg("|".join, axis=1))
    w = d.pivot_table(index="dataset", columns="setup", values="macro_f1")
    have = {i: frozenset(w.columns[w.loc[i].notna()]) for i in w.index}
    size = lambda s: sum(s <= h for h in have.values()) * len(s)
    best = max(sorted(set(have.values()), key=sorted), key=size)
    w = w.loc[[i for i in w.index if best <= have[i]], sorted(best)]
    r = w.rank(axis=1, ascending=False).mean().sort_values()
    pairs = list(itertools.combinations(w.columns, 2))
    p = dict(zip(map(frozenset, pairs), holm([wilcoxon_p(w[a] - w[b]) for a, b in pairs])))
    n, k = w.shape
    t = pd.DataFrame({"setup": r.index, "mean_rank": r.values, "macro_f1": w[r.index].mean().values,
                      "p_vs_best": [p.get(frozenset((s, r.index[0])), np.nan) for s in r.index]})
    t = t.merge(d.drop_duplicates("setup")[["setup", "rep_family"]], on="setup")
    fr = stats.friedmanchisquare(*[w[c] for c in w])
    t.attrs = dict(datasets=n, setups=k, friedman_chi2=fr.statistic, friedman_p=fr.pvalue,
                   critical_difference=stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n)))
    return t


def table_06_cost(x: Data):
    """Accuracy against fine-tuned RoBERTa on 20 datasets, and medians of the timing benchmark (4 datasets, 3 seeds)."""
    keys = ["rep", "model"]
    d = read(x.results, "timing")
    # BPE and subword models at the scale 0.02: only the training differs from the scale 1.0 of the benchmark. Thus,
    # its time and energy come from a second session, and speed and memory from the benchmark.
    second = read(x.results, "timing_scale")
    second = second[second.emb_init_std == 0.02]
    training = ["train_wall_s", "train_gpu_energy_above_idle_J"]
    at = d.set_index(keys + ["dataset", "seed"])
    at.loc[pd.MultiIndex.from_frame(second[keys + ["dataset", "seed"]]), training] = second[training].values
    d = at.reset_index()
    t = d.groupby(keys).agg(train_s=("train_wall_s", "median"),
                            gpu_energy_kj=("train_gpu_energy_above_idle_J", lambda v: v.median() / 1000),
                            docs_per_s=("infer_docs_per_s", "median"), latency_ms=("latency_ms_p50", "median"),
                            gpu_memory_mb=("peak_vram_mb", "median")).sort_values("gpu_energy_kj", ascending=False)
    time = d.pivot_table(index="dataset", columns=keys, values="train_wall_s")
    ref = ("FacebookAI/roberta-base", "finetune")
    # The same setups in the main grid: seeds averaged, one value per dataset.
    design = ["handling", "heads", "bpe_vocab"]
    same = x.full[(x.full.corruption == 0.0) & x.full.vocab_cap.isna()].merge(
        d[keys + design].drop_duplicates().fillna(-1), how="inner", left_on=keys, right_on=keys, suffixes=("", "_timed"))
    for c in design:
        same = same[same[c].fillna(-1) == same[f"{c}_timed"]]
    same = same[same.emb_init_std.isna() | (same.emb_init_std == 0.02)]
    f1 = same.pivot_table(index="dataset", columns=keys, values="macro_f1")
    f1 = f1[f1[ref].notna()]
    for s in t.index:
        t.loc[s, "macro_f1"] = f1[s].mean()
        t.loc[s, ["speedup_min", "speedup_max"]] = (time[ref] / time[s]).min(), (time[ref] / time[s]).max()
        if s != ref:
            t.loc[s, ["d_f1", "p"]] = (f1[s] - f1[ref]).mean(), wilcoxon_p(f1[s] - f1[ref])
    return t.assign(p=holm(t.p)).reset_index()


# ------------------------------------------------------------------ Section 5.3
def changes(d):
    """Per run: change from rho = 0 to rho = 0.2 in the same trained model."""
    cols = ["macro_f1", "under5_rate", "fertility", "trunc_rate"]
    w = d.pivot_table(index=["run_key", "dataset", "rep_family", "rep", "model"], columns="corruption", values=cols)
    return pd.DataFrame({c: w[c][0.2] - w[c][0.0] for c in cols}).dropna(subset=["macro_f1"]).reset_index()


def table_07_real_words(x: Data):
    """Pseudo-words against real words, on the same runs: one run per cell, full training set."""
    real = read(x.results, "grid_real_words").drop(columns="run_key").rename(columns={"source_run_key": "run_key"})
    cell = ["dataset", "rep", "model", "handling", "emb_init_std", "heads", "bpe_vocab"]
    runs = real[(real.corruption == 0.0) & (real.train_frac == 1.0)].sort_values("run_key").drop_duplicates(cell).run_key
    real = real[real.run_key.isin(runs)]
    pseudo, real, rows = changes(x.full[x.full.run_key.isin(real.run_key)]), changes(real), []
    for f, label in FAMILY.items():
        a, b = (d[d.rep_family == f].groupby("dataset")[["macro_f1", "fertility"]].mean() for d in (pseudo, real))
        rows.append(dict(family=label, runs=int((real.rep_family == f).sum()), loss_pseudo=a.macro_f1.mean(),
                         loss_real=b.macro_f1.mean(), loss_p=wilcoxon_p(b.macro_f1 - a.macro_f1),
                         pieces_pseudo=a.fertility.mean(), pieces_real=b.fertility.mean(),
                         pieces_p=np.nan if f in ("sparse", "scratch") else wilcoxon_p(b.fertility - a.fertility)))
    t = pd.DataFrame(rows)
    return t.assign(loss_p=holm(t.loss_p), pieces_p=holm(t.pieces_p))


def slopes(d, axis, min_change):
    """Per run: slope of macro-F1 on a coverage axis over the corruption levels. Runs with a flat axis are left out."""
    d = d.dropna(subset=[axis])
    g = d.groupby("run_key")
    dx, dy = d[axis] - g[axis].transform("mean"), d.macro_f1 - g.macro_f1.transform("mean")
    s = (dx * dy).groupby(d.run_key).sum() / (dx ** 2).groupby(d.run_key).sum()
    s = s[(g[axis].max() - g[axis].min() >= min_change) & (g.corruption.nunique() >= 2)].rename("slope")
    return d.drop_duplicates("run_key").set_index("run_key").join(s, how="inner")


def table_08_handlings(x: Data):
    """Slope of macro-F1 on the share of rare units, for the handlings of the word models."""
    s = slopes(x.grid[x.grid.rep_family == "scratch"], "under5_rate", 0.005)
    w = s.groupby(["dataset", "handling", "emb_init_std"]).slope.mean().unstack(["handling", "emb_init_std"])
    # Subword composition is used with pooling only: its reference is zero vectors with pooling.
    pool = s[(s.model == "pool") & s.vocab_cap.isna() & (s.handling == "zero")]
    pool = pool.groupby(["dataset", "emb_init_std"]).slope.mean().unstack("emb_init_std")
    reference = lambda h, scale: pool[scale] if h == "subword_compose" else w["zero", scale]
    t = pd.DataFrame({"handling": list(HANDLING)}).set_index("handling")
    for scale in (0.02, 1.0):
        for h in HANDLING:
            if (h, scale) in w:
                t.loc[h, f"slope_{scale}"] = w[h, scale].median()
                if h != "zero":
                    t.loc[h, f"p_{scale}"] = wilcoxon_p(w[h, scale] - reference(h, scale))
        t[f"p_{scale}"] = holm(t[f"p_{scale}"])
    for h in HANDLING:
        if (h, 0.02) in w:
            d = w[h, 1.0] - w[h, 0.02]
            t.loc[h, ["change", "p_change"]] = d.median(), wilcoxon_p(d)
    t["p_change"] = holm(t.p_change)
    return t.rename(index=HANDLING).reset_index()


ATTENTION = ["loss", "flip_rate", "cls_cos_dist", "piece_share", "att_inserted", "att_ratio"]


def attention_by_dataset(x: Data):
    d = read(x.results, "attention")
    d["loss"] = d.macro_f1 - d.source_run_key.map(d[d.version == "clean"].set_index("source_run_key").macro_f1)
    return d[d.version != "clean"].groupby(["version", "dataset"])[ATTENTION].mean()


def table_09_attention(x: Data):
    """Fine-tuned encoders at rho = 0.2: four corrupted versions with the same positions."""
    g = attention_by_dataset(x)
    rows = {v: g.loc[v].mean() for v in ("pseudo", "real", "real_whole", "real_split")}
    for a, b in (("real", "pseudo"), ("real_whole", "real_split")):
        d = g.loc[a] - g.loc[b]
        rows[f"p, {a} against {b}"] = pd.Series(holm([wilcoxon_p(d[m]) for m in ATTENTION]), ATTENTION)
    return pd.DataFrame(rows).T.rename_axis("version").reset_index()


# ------------------------------------------------------------------ Section 5.4
def table_10_families(x: Data):
    """Loss and effective robustness under a domain shift per family, against sparse models."""
    r = effective_robustness(x.shift, SOURCE, TARGET)
    r.loc[r.rep.str.contains("Embedding-4B"), "rep_family"] = "frozen_4b"
    r = r.assign(pair=r.dataset.map(pair_of), loss=r.x - r.y)
    m = r.groupby(["rep_family", "pair"])[["x", "y", "loss", "ER"]].mean()
    t = m.groupby("rep_family").mean().rename(columns={"x": "source_f1", "y": "target_f1"})
    fams = ["pretrained", "frozen", "frozen_4b", "scratch", "bpe"]
    for c, sign in (("loss", -1), ("ER", 1)):
        d = {f: sign * (m.loc[f, c] - m.loc["sparse", c]) for f in fams}
        t.loc[fams, f"{c}_gain_vs_sparse"] = [d[f].mean() for f in fams]
        t.loc[fams, f"{c}_p"] = holm([wilcoxon_p(d[f]) for f in fams])
    t.attrs["p_4b_vs_small_frozen"] = wilcoxon_p(m.loc["frozen_4b", "loss"] - m.loc["frozen", "loss"])
    return t.loc[fams + ["sparse"]].reset_index()


def loss_by_pair(d):
    g = d.groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption").dropna(subset=[SOURCE, TARGET])
    return (g[SOURCE] - g[TARGET]).groupby(pair_of).mean()


def table_11_link(x: Data):
    """Link between the two kinds of robustness, and the tests on the added pairs and models.

    The main test uses the setups that were chosen first. A second test adds the later models at scale 0.02."""
    first_grid, first_shift = x.grid[~x.grid.later], x.shift[~x.shift.later]
    grid = pd.concat([first_grid, x.newer], ignore_index=True)
    shift = pd.concat([first_shift, x.newer_shift], ignore_index=True)
    rows = []

    def link(name, data, a, b):
        r, p = spearman(a, b)
        rows.append(dict(test=name, data=data, effect=r, p=p))

    def group(tests):
        for (name, data, d, alt), h in zip(tests, holm([wilcoxon_p(t[2], t[3]) for t in tests])):
            rows.append(dict(test=name, data=data, effect=d.mean(), p=wilcoxon_p(d, alt), p_holm=h))

    t = [C.contrast_table(d, p).loss for d, p in ((x.grid, False), (C.shift_levels(x.shift), True))]
    link("Link, 17 single choices", "21 pairs", *t)
    all_grid = pd.concat([x.grid, x.newer], ignore_index=True)
    all_shift = pd.concat([x.shift, x.newer_shift], ignore_index=True)
    for g, d, later in ((grid, shift, ""), (all_grid, all_shift, " (with the later setups)")):
        for data, part in (("21 pairs", d), ("first 13 pairs", d[~added(d)]), ("8 added pairs", d[added(d)])):
            s, e = S.scores(g, part), S.er_scores(g, part)
            link(f"Link, {len(s)} setups{later}", data, s.loss_unseen, s.loss_shift)
            link(f"Link, {len(e)} setups{later}, with ER", data, e.er_unseen, e.er_shift)
    for g, d in ((first_grid, first_shift), (x.grid, x.shift)):
        s = S.scores(g, d)
        link(f"Link, {len(s)} setups (without the additional models)", "21 pairs", s.loss_unseen, s.loss_shift)

    general = lambda d: d[(d.rep_family == "pretrained") & d.rep.isin(S.GENERAL)]
    random_init = lambda d: d[d.rep_family == "random_init"]
    new, new_random = first_shift[added(first_shift)], x.newer_shift[added(x.newer_shift)]
    er = as_levels(effective_robustness(new, SOURCE, TARGET))
    choice = {c[0]: c for c in C.CONTRASTS}
    effect = lambda d, c: C.per_unit(C.prepare(d), choice[c], pairs=True).loss.dropna()
    group([("Pretrained encoder vs small Transformer, loss", "8 added pairs",
            effect(C.shift_levels(new), "Pretrained encoder, fine-tuned vs small Transformer"), "greater"),
           ("Pretrained vs random weights, loss", "8 added pairs",
            (loss_by_pair(random_init(new_random)) - loss_by_pair(general(new))).dropna(), "greater"),
           ("BPE 1k vs 8k, loss", "8 added pairs", effect(C.shift_levels(new), "BPE 1k vs 8k"), "greater"),
           ("BPE 1k vs 8k, ER", "8 added pairs", effect(er, "BPE 1k vs 8k"), "greater")])

    old, old_newer = x.shift[~added(x.shift)], x.newer_shift[~added(x.newer_shift)]
    level = lambda d: d.groupby(["dataset", "corruption"]).macro_f1.mean().unstack("corruption")
    p, r = level(general(x.full)), level(random_init(x.newer))
    small = C.select(C.prepare(old), C.SMALL_TRANSFORMER)
    group([("Pretrained vs random weights, clean macro-F1", "22 datasets", (p[0.0] - r[0.0]).dropna(), "greater"),
           ("Pretrained vs random weights, loss with unseen words (positive = loses more)", "22 datasets",
            ((p[0.0] - p[0.2]) - (r[0.0] - r[0.2])).dropna(), "two-sided"),
           ("Pretrained vs random weights, loss", "first 13 pairs",
            (loss_by_pair(random_init(old_newer)) - loss_by_pair(general(old))).dropna(), "greater"),
           ("Newer pretrained models vs small Transformer, loss", "first 13 pairs",
            (loss_by_pair(small) - loss_by_pair(old_newer[old_newer.rep_family == "pretrained"])).dropna(), "greater")])
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ numbers in the text of Section 5
def text_unseen_loss(x: Data):
    """Section 5.3: change of macro-F1 with 20 % pseudo-words (full training set, no vocabulary cap)."""
    c = changes(x.full[x.full.vocab_cap.isna()])
    c["group"] = np.where(c.rep_family == "sparse", c.rep, c.rep_family)
    t = c.groupby("group").agg(runs=("macro_f1", "size"), change=("macro_f1", "mean"), median=("macro_f1", "median"),
                               rare_units=("under5_rate", "mean"), extra_pieces=("fertility", "mean"))
    return t.reset_index()


def text_roberta_advantage(x: Data):
    """Section 5.3, last paragraph: fine-tuned RoBERTa against ten setups, on clean text and at rho = 0.2."""
    d = C.prepare(x.grid)
    d = d[d.vocab_cap == "nan"]
    word = dict(rep="word", handling="zero", emb_init_std="0.02")
    others = {"BERT-base, fine-tuned": dict(rep="google-bert/bert-base-uncased"),
              "Frozen Qwen3-Embedding-0.6B + LR": dict(rep="Qwen/Qwen3-Embedding-0.6B"),
              "Frozen bge-base + LR": dict(rep="BAAI/bge-base-en-v1.5"), "TF-IDF characters + LR": dict(rep="tfidf_char"),
              "TF-IDF words + LR": dict(rep="tfidf_word"), "Word counts + NB": dict(rep="counts_word"),
              "Word pooling": dict(**word, model="pool"), "Word CNN": dict(**word, model="cnn"),
              "Word Transformer": dict(**word, model="transformer", heads="4.0"),
              "BPE Transformer (8,000)": dict(rep="bpe", model="transformer", bpe_vocab="8000.0", emb_init_std="0.02")}
    level = lambda spec: C.select(d, spec).groupby(["corruption", "dataset"]).macro_f1.mean()
    ref, rows = level(dict(rep="FacebookAI/roberta-base")), []
    for name, spec in others.items():
        diff = (level(spec) - ref).dropna()
        rows.append(dict(setup=name, **{f"diff_{r}": diff[r].mean() for r in (0.0, 0.2)},
                         **{f"p_{r}": wilcoxon_p(diff[r]) for r in (0.0, 0.2)}))
    t = pd.DataFrame(rows)
    return t.assign(**{c: holm(t[c]) for c in ("p_0.0", "p_0.2")})


def text_deletion(x: Data):
    """Section 5.3: loss when the same words are replaced or only deleted."""
    d = read(x.results, "deletion")
    w = d.pivot_table(index=["family", "dataset", "source_run_key"], columns="condition", values="macro_f1")
    loss = pd.DataFrame({k: w["clean|none"] - w[f"{k}|none"] for k in ("pseudo", "real", "delete")}).dropna()
    g = loss.groupby(["family", "dataset"]).mean()
    t = g.groupby("family").mean()
    t["p_replaced_vs_deleted"] = holm([wilcoxon_p(g.loc[f].pseudo - g.loc[f].delete) for f in t.index])
    return t.reset_index()


def text_extra_pieces(x: Data):
    """Section 5.3: loss of macro-F1 per extra piece per word (slope on fertility within a run)."""
    d = slopes(x.grid[x.grid.rep_family.isin(["bpe", "frozen", "pretrained"])], "fertility", 0.01)
    w = d.groupby(["rep_family", "dataset"]).slope.mean()
    rows = [dict(family=f, slope=v.median(), datasets=len(v), datasets_below_zero=int((v < 0).sum()), p=wilcoxon_p(v))
            for f, v in w.groupby("rep_family")]
    return pd.DataFrame(rows)


def text_truncation(x: Data):
    """Section 5.3: does the loss of BPE models follow the extra pieces or the lost end of the document?"""
    d = x.full[x.full.rep_family == "bpe"]
    c = changes(d)
    end = d[d.corruption == 0.2].groupby("dataset").trunc_rate.mean()
    short, rows = c[c.dataset.isin(end[end < 0.05].index)], []
    for name, s, cols in (("all datasets", c, ["fertility", "trunc_rate"]), ("almost no truncation", short, ["fertility"])):
        m = sm.OLS(-s.macro_f1, sm.add_constant(s[cols]))
        plain, cluster = m.fit(), m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.dataset)[0]})
        rows += [dict(data=name, datasets=s.dataset.nunique(), axis=k, coefficient=plain.params[k], p=plain.pvalues[k],
                      p_clustered_by_dataset=cluster.pvalues[k]) for k in cols]
    return pd.DataFrame(rows)


def text_heads(x: Data):
    """Section 5.3: gain of zero vectors over random rows per doubling of the attention heads."""
    d = x.grid[(x.grid.model == "transformer") & x.grid.heads.notna()]
    keys = ["emb_init_std", "dataset", "heads", "seed", "train_frac", "corruption"]
    w = d.pivot_table(index=keys, columns="handling", values="macro_f1")
    g = (w.zero - w.random_rows).dropna().groupby(["emb_init_std", "dataset", "heads", "seed"]).mean().rename("gain").reset_index()
    fits = {s: stats.linregress(np.log2(v.heads), v.gain) for s, v in g.groupby("emb_init_std")}
    return pd.DataFrame([dict(scale=s, gain_per_doubling=f.slope, p=f.pvalue) for s, f in fits.items()])


def text_correlations(x: Data):
    """Sections 5.1 and 5.3: correlations of clean macro-F1 with robustness, and of the [CLS] distance with the loss."""
    s, a = S.scores(x.grid, x.shift), attention_by_dataset(x)
    rows = [("clean macro-F1 and robustness to unseen words, setups", s.clean, -s.loss_unseen),
            ("clean macro-F1 and robustness to a shift, setups", s.clean, -s.loss_shift),
            ("[CLS] distance and change of macro-F1, datasets and versions", a.cls_cos_dist, a.loss)]
    return pd.DataFrame([dict(correlation=n, n=len(u), spearman=stats.spearmanr(u, v).statistic,
                              p=stats.spearmanr(u, v).pvalue) for n, u, v in rows])


def text_equivalence(x: Data):
    """Section 5.4: is the effect of a design choice on the loss under shift zero within 0.01 macro-F1?"""
    d = C.prepare(C.shift_levels(x.shift))
    rows = []
    for c in C.CONTRASTS:
        if c[0].startswith(("Pretrained", "BPE 8k", "BPE 1k", "TF-IDF words")):
            continue
        v = C.per_unit(d, c, pairs=True).loss.dropna()
        rows.append(dict(contrast=c[0], effect=v.mean(), p=max(wilcoxon_p(v + MARGIN, "greater"), wilcoxon_p(v - MARGIN, "less"))))
    t = pd.DataFrame(rows)
    return t.assign(p=holm(t.p), equivalent=holm(t.p) < 0.05)


def text_mixed_model(x: Data):
    """Section 5.4: the effects on the loss under shift with a random intercept for pairs that share a corpus."""
    d, rows = C.prepare(C.shift_levels(x.shift)), []
    corpus = lambda pair: next((g for k, g in CORPORA.items() if pair.startswith(k)), pair)
    for c in C.CONTRASTS:
        v = C.per_unit(d, c, pairs=True).loss.dropna().rename("y").reset_index()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm("y ~ 1", v, groups=v.dataset.map(corpus)).fit(reml=True)
        rows.append(dict(contrast=c[0], effect=m.params["Intercept"], p=m.pvalues["Intercept"]))
    t = pd.DataFrame(rows)
    return t.assign(p=holm(t.p))


def text_rare_units(x: Data):
    """Section 5.4: rise of the share of rare units under a shift and at rho = 0.2."""
    def rise(d, a, b):
        w = d.pivot_table(index=["dataset", "rep_family", "run_key"], columns="corruption", values="under5_rate")
        return (w[b] - w[a]).groupby(["dataset", "rep_family"]).mean().groupby("rep_family").mean()
    return pd.DataFrame({"shift": rise(x.shift, SOURCE, TARGET), "unseen_words": rise(x.full, 0.0, 0.2)}).reset_index()


TABLES = [table_05_contrasts, table_c2_scales, ranks, table_06_cost, table_07_real_words, table_08_handlings,
          table_09_attention, table_10_families, table_11_link, text_unseen_loss, text_roberta_advantage, text_deletion, text_extra_pieces,
          text_truncation, text_heads, text_correlations, text_equivalence, text_mixed_model, text_rare_units]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="output")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, report = Data(a.results), []
    for make in TABLES:
        t = make(x)
        t.to_csv(out / f"{make.__name__}.csv", index=False)
        extra = "; ".join(f"{k} = {v:.4g}" for k, v in t.attrs.items())
        report += [f"## {make.__name__}", "", make.__doc__.strip().split("\n")[0], "", "```",
                   t.round(4).to_string(index=False), "```", extra, ""]
        print(f"{make.__name__}: {len(t)} rows", flush=True)
    (out / "tables.md").write_text("\n".join(["# Tables of the article", ""] + report), encoding="utf-8")
    print(f"Written to {out}/ (all tables: tables.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
