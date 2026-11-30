"""Synthetic results with known effects. Follows PROTOCOL section 7.

True effects built in:
- macro-F1 falls linearly with under5_rate. The slope grows with domain_specificity.
- random_rows has an extra penalty that grows with random_mass.
  The penalty falls with log2(heads): factor 1 - 0.2 * log2(heads).
- pretrained encoders have a small slope. Some representations are better.
"""
import argparse
import json

import numpy as np

from .common import FT_RULE

TRUE_HEAD_PENALTY = 0.8   # penalty per unit random_mass at 1 head
TRUE_HEAD_DECAY = 0.2     # relative drop per doubling of heads

# rep_family, rep, model, handling, heads, bpe_vocab, quality offset, cover mult
def _configs():
    c = [("sparse", "tfidf_word", "lr", "none", None, None, 0.00, 1.0),
         ("sparse", "tfidf_char", "lr", "none", None, None, 0.01, 0.3),
         ("sparse", "counts_word", "nb", "none", None, None, -0.03, 1.0)]
    for h in ["random_rows", "unk_untrained", "unk_trained", "zero"]:
        c.append(("scratch", "word", "pool", h, None, None, -0.02, 1.0))
    c.append(("scratch", "word_subword", "pool", "subword_compose", None, None, -0.01, 0.5))
    for h in ["random_rows", "unk_trained", "zero"]:
        c.append(("scratch", "word", "cnn", h, None, None, -0.01, 1.0))
        for heads in [1, 2, 4, 8]:
            c.append(("scratch", "word", "transformer", h, heads, None, -0.03, 1.0))
    for v in [1000, 8000]:
        c.append(("bpe", "bpe", "pool", "none", None, v, -0.01, 0.4))
    c.append(("pretrained", "bert-base-uncased", "finetune", "pretrained", None, None, 0.05, 0.3))
    c.append(("frozen", "bge", "frozen_lr", "pretrained", None, None, 0.02, 0.3))
    return c


SLOPE = {"sparse": 0.8, "scratch": 1.0, "bpe": 0.5, "pretrained": 0.15, "frozen": 0.2}
COLS = ["run_key", "dataset", "domain", "language", "n_train_used", "n_classes",
        "rep_family", "rep", "model", "handling", "heads", "layers", "vocab_cap",
        "bpe_vocab", "train_frac", "seed", "emb_init_std", "corruption", "macro_f1",
        "accuracy", "train_time_s", "infer_time_s", "n_params", "peak_mem_mb",
        "device", "best_epoch", "epochs_run", "oov_rate", "under5_rate",
        "under20_rate", "type_oov_rate", "random_mass", "fertility",
        "cont_word_rate", "trunc_rate", "jsd_train_test", "domain_specificity",
        "zipf_alpha", "code_version", "timestamp", "config_json"]


def make_rows(n_datasets=6, seeds=(0, 1, 2), fracs=(0.1, 0.25, 0.5, 1.0),
              rhos=(0.0, 0.1, 0.2), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_datasets):
        spec = 0.05 + 0.4 * d / max(1, n_datasets - 1)
        base = rng.uniform(0.6, 0.9)
        n_full = int(rng.choice([3000, 8000, 20000, 40000]))
        zipf = rng.uniform(0.9, 1.2)
        slope_d = 0.4 + 1.5 * spec
        u5_d = 0.08 + 0.3 * spec
        for (fam, rep, model, hnd, heads, bv, q, mult) in _configs():
            for frac in fracs:
                for s in seeds:
                    key = "%d%s%s%s%s%s%d" % (d, rep, model, hnd, heads, frac, s)
                    noise_run = rng.normal(0, 0.01)
                    for rho in rhos:
                        u5 = u5_d * mult * (1 + 1.5 * (1 - frac)) + 0.9 * rho * (0.3 + 0.7 * mult)
                        u5 = float(np.clip(u5 + rng.normal(0, 0.005), 0.001, 0.95))
                        oov = 0.5 * u5
                        rm = oov if hnd in ("random_rows", "unk_untrained") else 0.0
                        f1 = base + q - SLOPE[fam] * slope_d * u5
                        if hnd == "random_rows":
                            hf = 1.0 if heads is None else 1 - TRUE_HEAD_DECAY * np.log2(heads)
                            f1 -= TRUE_HEAD_PENALTY * 0.8 * hf * rm
                        f1 += noise_run + rng.normal(0, 0.004)
                        f1 = float(np.clip(f1, 0.05, 0.99))
                        tmult = {"lr": 5, "nb": 1, "pool": 40, "cnn": 120,
                                 "transformer": 300, "finetune": 900}.get(model, 20)
                        dev = "cpu" if fam == "sparse" else "cuda"
                        cfg = dict(rep=rep, model=model, handling=hnd, heads=heads)
                        rows.append(dict(
                            run_key=key, dataset="ds%d" % d,
                            domain="dom%d" % (d % 3), language="en",
                            n_train_used=int(n_full * frac), n_classes=5,
                            rep_family=fam, rep=rep, model=model, handling=hnd,
                            heads=heads, layers=2 if model == "transformer" else None,
                            vocab_cap=None, bpe_vocab=bv, train_frac=frac, seed=s,
                            emb_init_std=1.0, corruption=rho, macro_f1=f1,
                            accuracy=min(0.99, f1 + 0.02),
                            train_time_s=float(tmult * frac * n_full / 10000
                                               * rng.uniform(0.9, 1.1)),
                            infer_time_s=1.0, n_params=100000, peak_mem_mb=500.0,
                            device=dev, best_epoch=3, epochs_run=5,
                            oov_rate=oov, under5_rate=u5, under20_rate=min(1.0, 1.4 * u5),
                            type_oov_rate=min(1.0, 1.5 * oov), random_mass=rm,
                            fertility=1.0 + 0.5 * (1 - mult) + 0.2 * spec,
                            cont_word_rate=0.1 + 0.3 * (1 - mult) * spec,
                            trunc_rate=0.05, jsd_train_test=0.1 + 0.2 * spec,
                            domain_specificity=spec, zipf_alpha=zipf,
                            ft_rule=FT_RULE if model == "finetune" else None,
                            code_version="synthetic", timestamp="2026-01-01T00:00:00",
                            config_json=json.dumps(cfg)))
    # Failed rows. The analysis must count and drop them.
    for r in rows[:5]:
        bad = dict(r)
        bad["status"] = "error"
        bad["macro_f1"] = None
        bad["run_key"] = "fail" + r["run_key"]
        rows.append(bad)
    return rows


def write(path, **kw):
    rows = make_rows(**kw)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_synthetic/runs_synth.jsonl")
    ap.add_argument("--datasets", type=int, default=6)
    a = ap.parse_args()
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print(write(a.out, n_datasets=a.datasets), "rows written")
