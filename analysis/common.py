"""Shared helpers: loading, table and figure writers, small stats tools."""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FT_RULE = "v2_max10ep_p2"  # the current fine-tuning rule; must equal repcov.run.FT_RULE

NUM_COLS = [
    "n_train_used", "n_classes", "heads", "layers", "vocab_cap", "bpe_vocab",
    "train_frac", "seed", "emb_init_std", "corruption", "macro_f1", "accuracy",
    "train_time_s", "infer_time_s", "n_params", "peak_mem_mb", "best_epoch",
    "epochs_run", "oov_rate", "under5_rate", "under20_rate", "type_oov_rate",
    "random_mass", "fertility", "cont_word_rate", "trunc_rate",
    "jsd_train_test", "domain_specificity", "zipf_alpha",
]
COVERAGE = [
    "oov_rate", "under5_rate", "under20_rate", "type_oov_rate", "random_mass",
    "fertility", "cont_word_rate", "trunc_rate", "jsd_train_test",
]
# Names in one place. Change here if the library spells them differently.
# Name contract with the library:
# model: lr, nb, pool, cnn, transformer, finetune, frozen_lr
# rep: tfidf_word, tfidf_char, counts_word, word, word_subword, bpe, <hf id>
# rep_family: sparse, scratch, bpe, pretrained, frozen
# handling: none, random_rows, unk_untrained, unk_trained, zero,
#           subword_compose, pretrained
# status: ok or error. emb_init_std in {1.0, 0.02} is a main axis.
REF_REP = "tfidf_word"
REF_MODEL = "lr"
TRANSFORMER_MODEL = "transformer"   # matched as lower-case substring of model
H_RANDOM = "random_rows"
H_ZERO = "zero"
H_UNK_TRAINED = "unk_trained"
# Config = these fields. Seed, train_frac, corruption and metrics are not part of it.
CONFIG_FIELDS = ["rep", "model", "handling", "heads", "layers", "vocab_cap",
                 "bpe_vocab", "emb_init_std", "lr"]
# Default learning rates of the library (repcov/run.py DEFAULT_LR). Main analyses use only
# these; other lr values come from the lr-calibration block and are reported separately.
DEFAULT_LR = {"pool": 1e-2, "cnn": 3e-3, "transformer": 1e-3}
KEYS = ["dataset", "rep_family", "cfg", "rep", "model", "handling",
        "train_frac", "corruption"]


class Skip(Exception):
    """Raised by a part when the needed rows are missing."""


def _cfg_label(r):
    s = "%s|%s|%s" % (r["rep"], r["model"], r["handling"])
    if pd.notna(r.get("heads")):
        s += "|h%d" % int(r["heads"])
    if pd.notna(r.get("bpe_vocab")):
        s += "|bpe%d" % int(r["bpe_vocab"])
    if pd.notna(r.get("vocab_cap")):
        s += "|V%d" % int(r["vocab_cap"])
    if pd.notna(r.get("layers")):
        s += "|L%d" % int(r["layers"])
    if pd.notna(r.get("emb_init_std")):
        s += "|std%g" % float(r["emb_init_std"])
    if pd.notna(r.get("lr")):
        s += "|lr%g" % float(r["lr"])
    return s


NON_GRID_FILES = {"mechanism.jsonl"}  # per-version rows of repcov.mechanism, not grid results


def load_results(path, kind="pseudo"):
    """Read all jsonl files. Return (ok rows, info dict).

    kind: "pseudo" = the grid rows (pseudo-word corruption I3); "real" = only the rows of the real-word
    control I3R (corruption_kind = "real", from repcov.rescore). The two kinds are never mixed."""
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*.jsonl"))
                       if os.path.basename(f) not in NON_GRID_FILES)
    else:
        files = [path]
    rows, bad = [], 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    bad += 1
    df = pd.DataFrame(rows)
    if len(df):
        ck = df["corruption_kind"] if "corruption_kind" in df else pd.Series(None, index=df.index)
        df = df[ck.fillna("pseudo") == kind].copy()
    info = {"n_files": len(files), "n_rows": len(df), "n_bad_lines": bad,
            "n_not_ok": 0, "status_counts": {}, "n_duplicates": 0}
    if df.empty:
        return df, info
    if "status" not in df.columns:
        df["status"] = "ok"
    df["status"] = df["status"].fillna("ok")
    info["status_counts"] = df["status"].value_counts().to_dict()
    info["n_not_ok"] = int((df["status"] != "ok").sum())
    df = df[df["status"] == "ok"].copy()
    # Fine-tune rows of rule v1 (fixed 3 epochs, no ft_rule field) are superseded by rule v2.
    if "model" in df:
        ft = df["model"] == "finetune"
        rule = df["ft_rule"] if "ft_rule" in df else pd.Series(None, index=df.index)
        old = ft & (rule.fillna("") != FT_RULE)
        info["n_superseded_ft"] = int(old.sum())
        df = df[~old].copy()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in ["dataset", "rep_family", "rep", "model", "handling"]:
        if c not in df:
            df[c] = "none"
        df[c] = df[c].fillna("none").astype(str)
    if "run_key" not in df:
        df["run_key"] = None
    for c in ["lr", "layers", "emb_init_std", "heads", "bpe_vocab", "vocab_cap"]:
        if c not in df:
            df[c] = np.nan
    n0 = len(df)
    df = df.drop_duplicates(subset=["run_key", "dataset", "seed", "corruption",
                                    "train_frac", "rep", "model", "handling",
                                    "heads", "layers", "bpe_vocab", "vocab_cap",
                                    "emb_init_std", "lr"],
                            keep="last")
    info["n_duplicates"] = n0 - len(df)
    df = df.dropna(subset=["macro_f1"])
    if df["run_key"].isna().any():
        alt = df[["dataset", "rep", "model", "handling", "heads", "bpe_vocab",
                  "vocab_cap", "emb_init_std", "train_frac", "seed"]].astype(str).agg("|".join, axis=1)
        df["run_key"] = df["run_key"].fillna(alt)
    df["lr"] = pd.to_numeric(df["lr"], errors="coerce")
    default_lr = df["model"].map(DEFAULT_LR)
    df["is_default_lr"] = df["lr"].isna() | default_lr.isna() | np.isclose(df["lr"], default_lr.fillna(-1))
    df["cfg"] = df.apply(_cfg_label, axis=1)
    df["cfg_full"] = ["|".join(str(v) for v in r)
                      for r in df[CONFIG_FIELDS].itertuples(index=False)]
    return df.reset_index(drop=True), info


def mean_over_seeds(df):
    """Mean of all numeric columns over seeds, per config and intervention."""
    cols = [c for c in NUM_COLS + ["n_train_used"] if c in df.columns
            and c not in ("seed", "heads", "train_frac", "corruption")]
    cols = list(dict.fromkeys(cols))
    g = df.groupby(KEYS, as_index=False)
    out = g[cols].mean()
    h = g["heads"].first()
    return out.merge(h, on=KEYS, how="left")


def reference_f1(df):
    """Per dataset reference: tfidf_word, lr, frac 1.0, rho 0, mean over seeds."""
    m = ((df["rep"] == REF_REP) & (df["model"] == REF_MODEL)
         & (df["train_frac"] == 1.0) & (df["corruption"] == 0))
    return df[m].groupby("dataset")["macro_f1"].mean()


def to_markdown(df, floatfmt="%.4g"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt % v)
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save_table(df, out, name, title=None):
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, name + ".csv"), index=False)
    with open(os.path.join(out, name + ".md"), "w", encoding="utf-8") as fh:
        if title:
            fh.write("# %s\n\n" % title)
        fh.write(to_markdown(df))


def save_fig(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# Grayscale friendly styles: gray level, line style and marker all differ.
_GRAYS = ["#000000", "#6e6e6e", "#a0a0a0", "#3c3c3c"]
_LINES = ["-", "--", ":", "-."]
_MARKS = ["o", "s", "^", "v", "D", "P", "X", "*"]


def style(i):
    return dict(color=_GRAYS[i % 4], linestyle=_LINES[(i // 2) % 4],
                marker=_MARKS[i % len(_MARKS)])


def ols_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc = x - x.mean()
    d = (xc ** 2).sum()
    if d < 1e-12:
        return np.nan
    return float((xc * (y - y.mean())).sum() / d)


def boot_slope_ci(x, y, n_boot=2000, seed=12345):
    """OLS slope with percentile bootstrap CI (resample rows)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xs, ys = x[idx], y[idx]
    xc = xs - xs.mean(axis=1, keepdims=True)
    yc = ys - ys.mean(axis=1, keepdims=True)
    den = (xc ** 2).sum(axis=1)
    ok = den > 1e-12
    sl = (xc * yc).sum(axis=1)[ok] / den[ok]
    if len(sl) < n_boot // 2:
        return np.nan, np.nan
    return float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))
