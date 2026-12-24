"""Resumable grid runner (PROTOCOL sections 6 and 7).

Usage:
  python -m repcov.run --grid configs/grid_cloud.yaml --out results/runs_cloud.jsonl
  python -m repcov.run --list --grid configs/grid_pc.yaml
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from . import coverage as cov
from . import embcache, pairing
from .data import data_root, dataset_available, label_index, load_dataset, stratified_indices
from .textproc import corrupt_docs, word_set, word_tokenize
from .vocab import build_vocab, count_tokens, encode_all, extend_vocab

MAX_LEN = 256
# Level -1 is no corruption: it scores the in-domain test set (test_in) of a shift dataset
# (data_prep/shifts.py, PROTOCOL item 16). Level 0 then scores the target-domain test set.
IN_DOMAIN = -1.0
MAX_EPOCHS = {"pool": 10, "cnn": 8, "transformer": 8}
# Small training sets get more epochs, so that every model gets at least MIN_STEPS updates.
MIN_STEPS = 1500
EPOCH_CAP = 40
PATIENCE = 3
DEFAULT_LR = {"pool": 1e-2, "cnn": 3e-3, "transformer": 1e-3}  # pool: lr check on r8; cnn/transformer: calibration block (dev macro-F1, r8 + ohsumed)


def epochs_for(model: str, n_train: int, batch: int = 64) -> int:
    """Return the max number of epochs for a scratch model and a train size."""
    steps = max(1, -(-n_train // batch))
    need = -(-MIN_STEPS // steps)
    return int(min(EPOCH_CAP, max(MAX_EPOCHS[model], need)))
CONFIG_KEYS = ["dataset", "rep", "model", "handling", "heads", "layers", "vocab_cap",
               "bpe_vocab", "train_frac", "seed", "emb_init_std", "lr"]
SCHEMA_FIELDS = [
    "run_key", "dataset", "domain", "language", "n_train_used", "n_classes", "rep_family", "rep",
    "model", "handling", "heads", "layers", "vocab_cap", "bpe_vocab", "train_frac", "seed",
    "emb_init_std", "lr", "corruption", "macro_f1", "dev_macro_f1", "accuracy", "train_time_s",
    "infer_time_s",
    "n_params", "n_params_trainable_seen", "peak_mem_mb", "device", "best_epoch", "epochs_run", "oov_rate", "under5_rate",
    "under20_rate", "type_oov_rate", "random_mass", "fertility", "cont_word_rate", "trunc_rate",
    "jsd_train_test", "domain_specificity", "zipf_alpha", "ft_rule", "weights_path", "weights_mb",
    "code_version", "timestamp",
    "config_json", "status", "error"]
FAMILY = {"lr": "sparse", "nb": "sparse", "pool": "scratch", "cnn": "scratch",
          "transformer": "scratch", "finetune": "pretrained", "frozen_lr": "frozen"}
DEFAULT_N_TRAIN = 20000  # assumed size of a dataset that is not on disk (for --list)


# ------------------------------------------------------------------ config handling

def family_of(cfg: dict) -> str:
    fam = FAMILY[cfg["model"]]
    if str(cfg.get("rep") or "").startswith("random:"):
        fam = "random_init"
    if fam == "scratch" and cfg["rep"] == "bpe":
        return "bpe"
    return fam


def normalize(cfg: dict) -> dict:
    """Fill all CONFIG_KEYS. Set axes that do not apply to null."""
    c = {k: cfg.get(k) for k in CONFIG_KEYS}
    if c["model"] not in FAMILY:
        raise ValueError(f"unknown model: {c['model']}")
    fam = family_of(c)
    c["train_frac"] = float(1.0 if c["train_frac"] is None else c["train_frac"])
    c["seed"] = int(c["seed"] or 0)
    if fam in ("sparse", "pretrained", "frozen", "random_init"):
        for k in ("handling", "heads", "layers", "vocab_cap", "bpe_vocab", "emb_init_std", "lr"):
            c[k] = None
        if fam in ("sparse", "frozen") and c["train_frac"] >= 1.0:
            c["seed"] = 0  # deterministic: one seed is enough
        return c
    c["emb_init_std"] = float(1.0 if c["emb_init_std"] is None else c["emb_init_std"])
    c["lr"] = float(DEFAULT_LR[c["model"]] if c["lr"] is None else c["lr"])
    if c["model"] == "transformer":
        c["heads"] = int(c["heads"] or 4)
        c["layers"] = int(c["layers"] or 2)
    else:
        c["heads"] = c["layers"] = None
    if fam == "bpe":
        c["handling"] = None
        c["vocab_cap"] = None
        c["bpe_vocab"] = int(c["bpe_vocab"])
    else:
        c["bpe_vocab"] = None
        if c["rep"] == "word_subword":
            c["handling"] = "subword_compose"
        if c["handling"] is None:
            raise ValueError("word-level scratch model needs a handling")
        if c["handling"] == "random_rows" and c["vocab_cap"] is not None:
            raise ValueError("random_rows with vocab_cap is not defined")
    return c


# Fine-tuning rule, version 2 (25 Nov 2026): the first PC grid used a fixed 3 epochs and nearly every
# run had its best dev score in epoch 3 (underfitting, also at f=1.0). Now every fine-tune runs up to
# FT_MAX_EPOCHS epochs with early stopping on dev macro-F1 (patience FT_PATIENCE); the best epoch is kept.
FT_RULE = "v2_max10ep_p2"
FT_MAX_EPOCHS = 10
FT_PATIENCE = 2
FT_BATCH = 32
FT_LR = 2e-5
FT_LR_RANDOM = 1e-4  # random weights need a larger step (PROTOCOL item 17)


def canonical_json(cfg: dict) -> str:
    """Config plus code version. A version bump changes every run_key (everything reruns).
    Fine-tune runs also carry FT_RULE, so a change of the fine-tune rule reruns only fine-tunes."""
    d = {k: cfg[k] for k in CONFIG_KEYS}
    d["code_version"] = __version__
    if cfg.get("model") == "finetune":
        d["ft_rule"] = FT_RULE
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def run_key(cfg: dict) -> str:
    return hashlib.sha1(canonical_json(cfg).encode()).hexdigest()


def handling_label(cfg: dict) -> str:
    if cfg["handling"]:
        return cfg["handling"]
    return "pretrained" if family_of(cfg) in ("pretrained", "frozen") else "none"


def load_registry(root=None):
    p = Path(__file__).resolve().parents[1] / "data" / "registry.yaml"
    if not p.is_file():
        return {}
    import yaml
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def registry_list(name: str, registry: dict) -> list:
    """Names or ids from data/registry.yaml for a reference '@name'.

    @registry_datasets: dataset names. @finetune_models: general encoders (hf_id).
    @frozen_models: embedding models (hf_id).
    """
    if not isinstance(registry, dict):
        return []
    if name == "registry_datasets":
        return [d["name"] for d in registry.get("datasets") or [] if isinstance(d, dict) and d.get("name")]
    models = [m for m in registry.get("models") or [] if isinstance(m, dict)]
    if name == "finetune_models":
        return [m["hf_id"] for m in models if m.get("kind") == "encoder"
                and str(m.get("domain", "")).startswith(("general", "multilingual")) and m.get("hf_id")]
    if name == "frozen_models":
        return [m["hf_id"] for m in models if m.get("kind") == "embedding" and m.get("hf_id")]
    return []


def resolve_ref(value, grid: dict, registry: dict) -> list:
    """Expand '@name' in a list. Use the registry if it gives ids, else registry_defaults."""
    out = []
    for v in value:
        if v in pairing.MODEL_TOKENS:
            out.append(v)  # resolved per dataset in expand_grid
        elif isinstance(v, str) and v.startswith("@"):
            name = v[1:]
            out.extend(registry_list(name, registry) or grid.get("registry_defaults", {}).get(name, []))
        else:
            out.append(v)
    return out


def expand_grid(grid: dict, registry: dict | None = None, only_datasets=None, root=None):
    """Return a list of (block_name, config, corruption_levels). Duplicates are removed.

    Special tokens: dataset '@all_datasets' (processed + registry datasets) or '@local_datasets' (processed
    datasets in the data root only); rep tokens
    '@general_encoder', '@domain_encoder', '@bert_base_en', '@frozen_embedders' are resolved
    per dataset from its domain and language (see pairing.py). A block may carry 'phase: N'.
    """
    registry = registry if registry is not None else load_registry()
    defaults = grid.get("defaults", {})
    index, runs = {}, []  # run_key -> its list of corruption levels
    for block in grid["blocks"]:
        spec = {**defaults, **block}
        name = spec.pop("name", "block")
        spec.pop("phase", None)
        corr = spec.pop("corruption", [0.0])
        corr = [float(x) for x in (corr if isinstance(corr, list) else [corr])]
        variants = spec.pop("variants", None) or [{}]
        if "datasets" in spec:
            spec["dataset"] = spec.pop("datasets")
        if isinstance(spec.get("dataset"), list) and {"@all_datasets", "@local_datasets"} & set(spec["dataset"]):
            names = []
            for v in spec["dataset"]:
                if v == "@all_datasets":
                    names.extend(pairing.all_datasets(registry, root))
                elif v == "@local_datasets":  # only the processed datasets in the data root (shift study)
                    names.extend(pairing.all_datasets({}, root))
                else:
                    names.append(v)
            spec["dataset"] = names
        axes = {k: (resolve_ref(v, grid, registry) if k in ("dataset", "rep") else v)
                for k, v in spec.items() if isinstance(v, list)}
        fixed = {k: v for k, v in spec.items() if not isinstance(v, list)}
        keys = list(axes)
        block_runs = []
        for combo in itertools.product(*[axes[k] for k in keys]):
            for var in variants:
                raw = {**fixed, **dict(zip(keys, combo)), **var}
                reps = [raw.get("rep")]
                if reps[0] in pairing.MODEL_TOKENS:
                    info = pairing.dataset_info(raw["dataset"], registry, root)
                    reps = pairing.models_for(reps[0], info["domain"], info["language"], registry)
                elif isinstance(reps[0], str) and reps[0].startswith("@"):
                    continue
                for rep in reps:
                    cfg = normalize({**raw, "rep": rep})
                    if only_datasets and cfg["dataset"] not in only_datasets:
                        continue
                    k = run_key(cfg)
                    if k in index:  # same config in two blocks: union of corruption levels
                        index[k][:] = sorted(set(index[k]) | set(corr))
                        continue
                    levels = list(corr)
                    index[k] = levels
                    block_runs.append((name, cfg, levels))
        block_runs.sort(key=lambda r: r[1]["dataset"])
        runs.extend(block_runs)
    return runs


# ------------------------------------------------------------------ time estimate

def timing_key(cfg: dict) -> str:
    m, rep = cfg["model"], cfg["rep"]
    if m == "lr":
        return f"lr_{rep}"
    if m == "nb":
        return "nb_counts_word"
    if m == "finetune":
        return "finetune"
    if m == "frozen_lr":
        return "frozen"
    if rep == "bpe":
        return f"bpe_{m}"
    if rep == "word_subword":
        return "pool_subword"
    return f"{m}_word"


def _overhead(timing, device, fam):
    ov = timing["overhead_s"]
    ov = ov.get(device, ov) if isinstance(ov.get(device), dict) else ov
    return ov.get(fam, 30.0)


def estimate_seconds(cfg, n_train, n_test, n_corr, timing, device) -> float:
    """Seconds for one run. Frozen embedding time is added by estimate_all (once per model)."""
    key = timing_key(cfg)
    fam = family_of(cfg)
    sec = timing["sec_per_1k_docs_epoch"][device].get(key, 10.0)
    n_used = n_train * cfg["train_frac"]
    epochs = timing["expected_epochs"].get(key, 5)
    if fam in ("scratch", "bpe"):  # epochs_for gives the cap. Early stopping ends earlier.
        epochs = epochs_for(cfg["model"], int(n_used)) * timing.get("early_stop_factor", 0.7)
    if fam == "frozen":
        return _overhead(timing, device, fam) + n_used / 1000 * 0.05 * 3  # LR fit only
    return _overhead(timing, device, fam) + n_used / 1000 * sec * epochs + n_test / 1000 * n_corr * sec / 3


def embed_seconds(cfg, n_train, n_dev, n_test, n_corr, timing, device) -> float:
    """Time to embed one dataset with one frozen model (all splits, all corruption levels)."""
    table = timing["embed_sec_per_1k_docs"][device]
    sec = table["qwen"] if "qwen" in cfg["rep"].lower() else table["base"]
    return (n_train + n_dev + n_test * n_corr) / 1000 * sec


def dataset_sizes(name, root=None):
    if dataset_available(name, root):
        meta = json.loads((data_root(root) / name / "meta.json").read_text(encoding="utf-8"))
        return meta.get("n_train", DEFAULT_N_TRAIN), meta.get("n_test", 5000), True
    return DEFAULT_N_TRAIN, 5000, False


def estimate_all(runs, timing, device, root=None) -> list[float]:
    """Estimated seconds per run. Frozen embeddings are charged once per (dataset, model)."""
    out, embedded = [], set()
    for _, cfg, corr in runs:
        n_tr, n_te, _ = dataset_sizes(cfg["dataset"], root)
        est = estimate_seconds(cfg, n_tr, n_te, len(corr), timing, device)
        if family_of(cfg) == "frozen" and (cfg["dataset"], cfg["rep"]) not in embedded:
            embedded.add((cfg["dataset"], cfg["rep"]))
            est += embed_seconds(cfg, n_tr, max(1, n_tr // 10), n_te, len(corr), timing, device)
        out.append(est)
    return out


def print_pairing(runs, registry, root=None):
    """One line per dataset: domain, language and the models paired with it."""
    names = []
    for _, c, _ in runs:
        if c["dataset"] not in names:
            names.append(c["dataset"])
    print(f"\n{'dataset':<26}{'lang':<5}{'domain encoder':<48}frozen models")
    for n in names:
        info = pairing.dataset_info(n, registry, root)
        enc = pairing.domain_encoder_name(info["domain"], info["language"])
        enc_id = pairing.model_id(registry, enc) if enc else "-"
        frozen = ",".join(pairing.models_for("@frozen_embedders", info["domain"], info["language"], registry))
        print(f"{n:<26}{pairing.lang_key(info['language']):<5}{enc_id[:46]:<48}{frozen}   [{info['domain']}]")


def print_list(runs, timing, device, root=None, phases=None, registry=None):
    """Runs and hours per block, cumulative hours after each block, and per phase."""
    est = estimate_all(runs, timing, device, root)
    by_block = {}
    for (name, cfg, corr), e in zip(runs, est):
        b = by_block.setdefault(name, dict(n=0, sec=0.0, missing=0))
        b["n"] += 1
        b["sec"] += e
        b["missing"] += not dataset_available(cfg["dataset"], root)
    print(f"{'block':<18}{'runs':>7}{'missing-data':>14}{'hours':>9}{'cumulative h':>14}   (device={device})")
    cum = tot_n = 0
    phase_h = {}
    for name, b in by_block.items():
        cum += b["sec"]
        tot_n += b["n"]
        ph = (phases or {}).get(name)
        phase_h[ph] = phase_h.get(ph, 0.0) + b["sec"]
        print(f"{name:<18}{b['n']:>7}{b['missing']:>14}{b['sec'] / 3600:>9.2f}{cum / 3600:>14.2f}")
    for ph, h in phase_h.items():
        if ph is not None:
            print(f"PHASE {ph} total: {h / 3600:.2f} h")
    print(f"{'GRAND TOTAL':<18}{tot_n:>7}{'':>14}{cum / 3600:>9.2f}")
    print(f"Datasets that are not on disk are assumed to have {DEFAULT_N_TRAIN} train docs. "
          "Calibrate configs/timing.yaml.")
    if registry:
        print_pairing(runs, registry, root)


# ------------------------------------------------------------------ dataset context

def load_ctx(name: str, root=None) -> dict:
    ds = load_dataset(name, root)
    l2i = label_index(ds)
    return dict(
        name=name, ds=ds, meta=ds["meta"], n_classes=len(l2i),
        labels=[lab for lab, _ in sorted(l2i.items(), key=lambda kv: kv[1])],
        texts={s: [d["text"] for d in ds[s]] for s in ("train", "dev", "test", "test_in") if s in ds},
        y={s: np.array([l2i[d["label"]] for d in ds[s]]) for s in ("train", "dev", "test", "test_in") if s in ds},
        cache={},
    )


def memo(ctx, key, fn):
    if key not in ctx["cache"]:
        ctx["cache"][key] = fn()
    return ctx["cache"][key]


def tokens_of(ctx, split):
    """Word tokens cut to MAX_LEN: the units a neural model sees. Used for vocabularies and counts."""
    return memo(ctx, ("tok", split), lambda: [word_tokenize(t)[:MAX_LEN] for t in ctx["texts"][split]])


def test_y(ctx, rho):
    """Labels of the test set that level rho scores."""
    if rho == IN_DOMAIN:
        if "test_in" not in ctx["y"]:
            raise ValueError(f"level {IN_DOMAIN} needs a shift dataset with test_in.jsonl: {ctx['name']}")
        return ctx["y"]["test_in"]
    return ctx["y"]["test"]


def test_docs(ctx, rho, seed):
    if rho == IN_DOMAIN:
        test_y(ctx, rho)
        return ctx["ds"]["test_in"]

    def make():
        forbidden = memo(ctx, "forbidden", lambda: word_set(
            t for s in ("train", "dev", "test") for t in ctx["texts"][s]))
        return corrupt_docs(ctx["ds"]["test"], rho, seed, forbidden)
    return memo(ctx, ("docs", rho, seed if rho > 0 else 0), make)


def test_texts(ctx, rho, seed):
    return memo(ctx, ("ttxt", rho, seed if rho > 0 else 0),
                lambda: [d["text"] for d in test_docs(ctx, rho, seed)])


def word_var(ctx, rho, seed):
    return memo(ctx, ("wvar", rho, seed if rho > 0 else 0),
                lambda: cov.word_variant(test_texts(ctx, rho, seed), MAX_LEN))


def sparse_var(ctx, kind, rho, seed):
    return memo(ctx, ("svar", kind, rho, seed if rho > 0 else 0),
                lambda: cov.sparse_variant(kind, test_texts(ctx, rho, seed)))


def dataset_specificity(ctx):
    return memo(ctx, "domspec", lambda: cov.domain_specificity(
        tokens_of(ctx, "test"), ctx["meta"].get("language")))


# ------------------------------------------------------------------ one run per family
# Each function returns (info, results). results is a list of dicts, one per corruption level:
# {rho, macro_f1, accuracy, infer_time_s, coverage}.

def score(y, pred):
    from .models import macro_f1
    return macro_f1(y, pred), float(np.mean(np.asarray(pred) == np.asarray(y)))


def run_sparse(cfg, ctx, idx, corr):
    from .models import fit_sparse
    from .train import track_memory
    kind, seed = cfg["rep"], cfg["seed"]
    tr_texts = [ctx["texts"]["train"][i] for i in idx]
    with track_memory("cpu") as mem:
        t0 = time.perf_counter()
        fit = fit_sparse(kind, tr_texts, ctx["y"]["train"][idx], ctx["texts"]["dev"], ctx["y"]["dev"])
        train_time = time.perf_counter() - t0
    results = []
    for rho in corr:
        texts = test_texts(ctx, rho, seed)
        t0 = time.perf_counter()
        pred = fit["predict"](texts)
        infer = time.perf_counter() - t0
        f1, acc = score(test_y(ctx, rho), pred)
        c = cov.sparse_coverage(fit["train_hash"], sparse_var(ctx, kind, rho, seed))
        results.append(dict(rho=rho, macro_f1=f1, accuracy=acc, infer_time_s=infer, coverage=c))
    from . import weights
    saved = weights.save_sklearn(cfg, run_key(cfg), "sparse", fit["objects"],
                         metrics=dict(best_dev_f1=fit["best_dev_f1"], best_param=fit["best_param"],
                                      n_train=len(idx), labels=ctx.get("labels")))
    info = dict(train_time_s=train_time, n_params=fit["n_params"], peak_mem_mb=mem["peak_mem_mb"],
                n_params_trainable_seen=fit["n_params"], best_dev_f1=fit["best_dev_f1"],
                best_epoch=None, epochs_run=None, device="cpu", **saved)
    return info, results


def _eval_scratch(cfg, ctx, corr, model, device, encode_variant):
    """Evaluate a trained scratch model on every corruption level."""
    from .train import predict_scratch
    results = []
    for rho in corr:
        m, ids, c = encode_variant(model, rho)
        t0 = time.perf_counter()
        pred = predict_scratch(m, ids, device)
        infer = time.perf_counter() - t0
        f1, acc = score(test_y(ctx, rho), pred)
        results.append(dict(rho=rho, macro_f1=f1, accuracy=acc, infer_time_s=infer, coverage=c))
    return results


def run_word(cfg, ctx, idx, corr, device):
    from .models import build_scratch, count_nonembedding, count_params, with_extra_rows
    from .train import fit_scratch, prepare
    seed, h = cfg["seed"], cfg["handling"]
    tr_tok = [tokens_of(ctx, "train")[i] for i in idx]
    dev_tok, te_tok = tokens_of(ctx, "dev"), tokens_of(ctx, "test")
    vocab = build_vocab(h, tr_tok, dev_tok, te_tok, cfg["vocab_cap"])
    train_ids = encode_all(vocab, tr_tok, MAX_LEN)
    dev_ids = encode_all(vocab, dev_tok, MAX_LEN)
    model = build_scratch(cfg["model"], vocab.n_rows, ctx["n_classes"],
                          subword=(h == "subword_compose"), frozen_rows=vocab.frozen_rows,
                          heads=cfg["heads"], layers=cfg["layers"] or 2,
                          emb_init_std=cfg["emb_init_std"], max_len=MAX_LEN, seed=seed)
    fit = fit_scratch(model, train_ids, ctx["y"]["train"][idx], dev_ids, ctx["y"]["dev"],
                      vocab=vocab, max_epochs=epochs_for(cfg["model"], len(idx)), device=device, seed=seed,
                      lr=cfg["lr"], patience=PATIENCE)
    train_counter = count_tokens(tr_tok)
    from . import weights
    saved = weights.save_word_model(
        cfg, run_key(cfg), model, vocab, train_counter,
        arch=dict(model=cfg["model"], n_rows=vocab.n_rows, n_classes=ctx["n_classes"], heads=cfg["heads"],
                  layers=cfg["layers"] or 2, max_len=MAX_LEN, subword=(h == "subword_compose"),
                  emb_init_std=cfg["emb_init_std"], labels=ctx.get("labels")),
        metrics=dict(best_dev_f1=fit.get("best_dev_f1"), best_epoch=fit.get("best_epoch"),
                     epochs_run=fit.get("epochs_run"), n_train=len(idx)))

    def encode_variant(m, rho):
        var = word_var(ctx, rho, seed)
        v2 = extend_vocab(vocab, var["tokens"])
        ids = encode_all(v2, var["tokens"], MAX_LEN)
        if v2.n_rows > vocab.n_rows:
            m = with_extra_rows(m, v2.n_rows - vocab.n_rows, cfg["emb_init_std"], seed + 7)
        prepare(m, v2, device)
        return m, ids, cov.word_coverage(v2, train_counter, var)

    results = _eval_scratch(cfg, ctx, corr, model, device, encode_variant)
    d = model.emb.weight.shape[1] if hasattr(model.emb, "weight") else model.emb.word.weight.shape[1]
    seen = vocab.trained.copy()
    seen[0] = False
    for r in vocab.frozen_rows:
        seen[r] = False
    n_seen = int(seen.sum()) * d
    if h == "subword_compose":
        from .vocab import word_buckets
        buckets = np.unique(np.concatenate([word_buckets(vocab, w) for w in vocab.stoi] or [np.zeros(0, int)]))
        n_seen += len(buckets) * d
    info = dict(fit, n_params=count_params(model), device=device,
                n_params_trainable_seen=n_seen + count_nonembedding(model), **saved)
    return info, results


def run_bpe(cfg, ctx, idx, corr, device):
    from .models import bpe_ids, build_scratch, count_nonembedding, count_params, train_bpe
    from .train import fit_scratch, prepare
    seed = cfg["seed"]
    tr_texts = [ctx["texts"]["train"][i] for i in idx]
    tok = train_bpe(tr_texts, cfg["bpe_vocab"])
    fn = cov.bpe_encode_fn(tok)
    train_ids = bpe_ids(tok, tr_texts, MAX_LEN)
    dev_ids = bpe_ids(tok, ctx["texts"]["dev"], MAX_LEN)
    model = build_scratch(cfg["model"], tok.get_vocab_size() + 1, ctx["n_classes"],
                          heads=cfg["heads"], layers=cfg["layers"] or 2,
                          emb_init_std=cfg["emb_init_std"], max_len=MAX_LEN, seed=seed)
    fit = fit_scratch(model, train_ids, ctx["y"]["train"][idx], dev_ids, ctx["y"]["dev"],
                      max_epochs=epochs_for(cfg["model"], len(idx)), device=device, seed=seed,
                      lr=cfg["lr"], patience=PATIENCE)
    from . import weights
    saved = weights.save_bpe_model(
        cfg, run_key(cfg), model, tok,
        arch=dict(model=cfg["model"], n_rows=tok.get_vocab_size() + 1, n_classes=ctx["n_classes"],
                  heads=cfg["heads"], layers=cfg["layers"] or 2, max_len=MAX_LEN,
                  emb_init_std=cfg["emb_init_std"], labels=ctx.get("labels")),
        metrics=dict(best_dev_f1=fit.get("best_dev_f1"), best_epoch=fit.get("best_epoch"),
                     epochs_run=fit.get("epochs_run"), n_train=len(idx)))
    train_counter = cov.subword_variant(fn, tr_texts, MAX_LEN)["counter"]

    def encode_variant(m, rho):
        texts = test_texts(ctx, rho, seed)
        prepare(m, None, device)
        c = cov.unit_coverage(train_counter, cov.subword_variant(fn, texts, MAX_LEN), scratch=True)
        return m, bpe_ids(tok, texts, MAX_LEN), c

    results = _eval_scratch(cfg, ctx, corr, model, device, encode_variant)
    n_seen = len({i for ids in train_ids for i in ids}) * model.emb.weight.shape[1]
    return dict(fit, n_params=count_params(model), device=device,
                n_params_trainable_seen=n_seen + count_nonembedding(model), **saved), results


def run_finetune(cfg, ctx, idx, corr, device):
    from .models import load_hf_classifier
    from .train import fit_hf, predict_hf
    seed = cfg["seed"]
    tr_texts = [ctx["texts"]["train"][i] for i in idx]
    model, tok = load_hf_classifier(cfg["rep"], ctx["n_classes"])
    opts = pairing.split_random(cfg["rep"])[0]  # longer recipe for random weights (PROTOCOL item 19)
    fit = fit_hf(model, tok, tr_texts, ctx["y"]["train"][idx], ctx["texts"]["dev"],
                 ctx["y"]["dev"], device=device, seed=seed, max_len=MAX_LEN,
                 batch_size=FT_BATCH, max_epochs=opts.get("ep", FT_MAX_EPOCHS), patience=opts.get("p", FT_PATIENCE),
                 lr=opts.get("lr", FT_LR_RANDOM if str(cfg["rep"]).startswith("random:") else FT_LR),
                 checkpoint=checkpoint_path(cfg))
    fn = cov.hf_encode_fn(tok)
    train_counter = cov.subword_variant(fn, tr_texts, MAX_LEN)["counter"]
    results = []
    for rho in corr:
        texts = test_texts(ctx, rho, seed)
        t0 = time.perf_counter()
        pred = predict_hf(model, tok, texts, device, max_len=MAX_LEN)
        infer = time.perf_counter() - t0
        f1, acc = score(test_y(ctx, rho), pred)
        c = cov.unit_coverage(train_counter, cov.subword_variant(fn, texts, MAX_LEN), scratch=False)
        results.append(dict(rho=rho, macro_f1=f1, accuracy=acc, infer_time_s=infer, coverage=c))
    from . import weights
    saved = weights.save_hf_model(cfg, run_key(cfg), model, tok,
                          metrics=dict(best_dev_f1=fit.get("best_dev_f1"), best_epoch=fit.get("best_epoch"),
                                       epochs_run=fit.get("epochs_run"), n_train=len(idx),
                                       labels=ctx.get("labels"),
                                       test_macro_f1={str(r["rho"]): r["macro_f1"] for r in results}))
    del model
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(fit, device=device, n_params_trainable_seen=fit["n_params"], **saved), results


def run_frozen(cfg, ctx, idx, corr, device):
    """Frozen embeddings + LR. Embeddings are cached on disk (embcache), so all train fractions share them.

    train_time_s = embedding time (train share + dev, from the cache record) + LR fit time.
    infer_time_s = test embedding time + LR predict time.
    """
    from .models import embed_texts, fit_frozen_lr, load_sentence_encoder
    from .train import track_memory
    seed, mid, name = cfg["seed"], cfg["rep"], ctx["name"]
    prefix = pairing.prefix_for(load_registry(), mid)
    try:
        dtype = pairing.model_entry(load_registry(), mid).get("dtype")
    except KeyError:
        dtype = None
    holder, peak = {}, [0.0]

    def embedder(texts):
        def fn():
            if "enc" not in holder:
                holder["enc"] = load_sentence_encoder(mid, device, dtype)
                embcache.update_info(name, mid, n_params=int(
                    sum(p.numel() for p in holder["enc"].parameters())))
            with track_memory(device) as mem:
                x = embed_texts(holder["enc"], [prefix + t for t in texts], max_len=MAX_LEN)
            peak[0] = max(peak[0], mem["peak_mem_mb"] or 0.0)
            embcache.update_info(name, mid, peak_mem_mb=max(peak[0], embcache.read_info(name, mid).get(
                "peak_mem_mb", 0.0)))
            return x
        return fn

    def get(split, texts, rho=0.0):
        return embcache.load_or_embed(name, mid, split, rho, seed, len(texts), embedder(texts))

    x_all, t_tr = get("train", ctx["texts"]["train"])
    x_dev, t_dev = get("dev", ctx["texts"]["dev"])
    x_tr = x_all[idx]
    with track_memory(device) as mem:
        t0 = time.perf_counter()
        clf, _, dev_f1 = fit_frozen_lr(x_tr, ctx["y"]["train"][idx], x_dev, ctx["y"]["dev"])
        fit_time = time.perf_counter() - t0
    train_time = t_tr * len(idx) / max(1, len(x_all)) + t_dev + fit_time
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
    except Exception:
        if "enc" not in holder:
            holder["enc"] = load_sentence_encoder(mid, device)
        tok = holder["enc"].tokenizer
    fn = cov.hf_encode_fn(tok)
    tr_texts = [ctx["texts"]["train"][i] for i in idx]
    train_counter = cov.subword_variant(fn, tr_texts, MAX_LEN)["counter"]
    results = []
    for rho in corr:
        texts = test_texts(ctx, rho, seed)
        x_te, t_te = get("test", texts, rho)
        t0 = time.perf_counter()
        pred = clf.predict(x_te)
        infer = t_te + time.perf_counter() - t0
        f1, acc = score(test_y(ctx, rho), pred)
        c = cov.unit_coverage(train_counter, cov.subword_variant(fn, texts, MAX_LEN), scratch=False)
        results.append(dict(rho=rho, macro_f1=f1, accuracy=acc, infer_time_s=infer, coverage=c))
    from . import weights
    saved = weights.save_sklearn(cfg, run_key(cfg), "frozen_lr", dict(clf=clf),
                         metrics=dict(best_dev_f1=dev_f1, n_train=len(idx), labels=ctx.get("labels")),
                         extra=dict(encoder=mid, prefix=prefix, max_len=MAX_LEN))
    info = embcache.read_info(name, mid)
    n_enc = info.get("n_params")
    if n_enc is None:
        if "enc" not in holder:
            holder["enc"] = load_sentence_encoder(mid, device)
        n_enc = sum(p.numel() for p in holder["enc"].parameters())
        embcache.update_info(name, mid, n_params=int(n_enc))
    n_params = int(n_enc) + clf.coef_.size + clf.intercept_.size
    pk = max(mem["peak_mem_mb"] or 0.0, info.get("peak_mem_mb", 0.0)) or None
    info = dict(train_time_s=train_time, n_params=int(n_params), peak_mem_mb=pk,
                n_params_trainable_seen=int(n_params), best_dev_f1=dev_f1,
                best_epoch=None, epochs_run=None, device=device, **saved)
    return info, results


def execute(cfg, ctx, corr, device):
    from .train import set_seed
    set_seed(cfg["seed"])
    idx = stratified_indices(ctx["y"]["train"], cfg["train_frac"], cfg["seed"])
    fam = family_of(cfg)
    if fam == "sparse":
        out = run_sparse(cfg, ctx, idx, corr)
    elif fam == "scratch":
        out = run_word(cfg, ctx, idx, corr, device)
    elif fam == "bpe":
        out = run_bpe(cfg, ctx, idx, corr, device)
    elif fam in ("pretrained", "random_init"):
        out = run_finetune(cfg, ctx, idx, corr, device)
    else:
        out = run_frozen(cfg, ctx, idx, corr, device)
    tr_tok = [tokens_of(ctx, "train")[i] for i in idx]
    zipf = cov.zipf_alpha(count_tokens(tr_tok))
    return len(idx), zipf, out


# ------------------------------------------------------------------ rows and output

def move_superseded_ft(path) -> int:
    """Move fine-tune rows of an old fine-tuning rule (rule v1 rows have no ft_rule) from a results file
    to results/superseded/<same name>. The launcher calls it before it starts the streams, when no other
    process writes the file. Returns the number of moved rows. Errors only print a warning: the analysis
    also drops these rows."""
    p = Path(path)
    if not p.exists():
        return 0
    try:
        keep, old = [], []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                keep.append(line)  # a broken line stays; the loaders skip it
                continue
            (old if r.get("model") == "finetune" and r.get("ft_rule") != FT_RULE else keep).append(line)
        if not old:
            return 0
        sup = p.parent / "superseded" / p.name
        sup.parent.mkdir(parents=True, exist_ok=True)
        with open(sup, "a", encoding="utf-8") as f:
            f.write("\n".join(old) + "\n")
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
        for i in range(10):  # OneDrive can hold the file for a moment
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if i == 9:
                    raise
                time.sleep(1.0)
        return len(old)
    except Exception as e:
        print(f"WARNING: could not move superseded fine-tune rows from {p}: {e!r}", flush=True)
        return 0


def base_row(cfg, ctx, key, rho):
    row = {k: None for k in SCHEMA_FIELDS}
    meta = ctx["meta"] if ctx else {}
    row.update({k: cfg[k] for k in CONFIG_KEYS})
    row.update(run_key=key, domain=meta.get("domain"), language=meta.get("language"),
               n_classes=ctx["n_classes"] if ctx else None,
               rep_family=family_of(cfg), handling=handling_label(cfg), corruption=rho,
               code_version=__version__,
               ft_rule=FT_RULE if cfg.get("model") == "finetune" else None,
               timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               config_json=canonical_json(cfg))
    return row


def result_rows(cfg, ctx, key, n_used, zipf, out):
    info, results = out
    rows = []
    for r in results:
        row = base_row(cfg, ctx, key, r["rho"])
        row.update({k: v for k, v in r["coverage"].items() if k in row})
        row.update(n_train_used=n_used, macro_f1=r["macro_f1"], accuracy=r["accuracy"],
                   infer_time_s=r["infer_time_s"], domain_specificity=dataset_specificity(ctx),
                   zipf_alpha=zipf, status="ok", dev_macro_f1=info.get("best_dev_f1"),
                   **{k: info.get(k) for k in ("train_time_s", "n_params", "n_params_trainable_seen", "peak_mem_mb",
                                               "device", "best_epoch", "epochs_run",
                                               "weights_path", "weights_mb")})
        rows.append(row)
    return rows


def error_rows(cfg, ctx, key, corr, exc):
    text = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:500]
    rows = []
    for rho in corr:
        row = base_row(cfg, ctx, key, rho)
        row.update(status="error", error=text)
        rows.append(row)
    return rows


def done_levels(path: Path, retry_errors: bool = False) -> dict:
    """run_key -> set of corruption levels that are in the out file."""
    out = {}
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if retry_errors and r.get("status") == "error":
                    continue
                out.setdefault(r.get("run_key"), set()).add(round(float(r.get("corruption") or 0.0), 6))
    return out


def missing_levels(levels: dict, key: str, corr) -> list:
    """Corruption levels of a run that are not in the out file yet."""
    have = levels.get(key, set())
    return [r for r in corr if round(r, 6) not in have]


def done_keys(path: Path, retry_errors: bool) -> set:
    """Run keys with at least one row (see done_levels for the exact test)."""
    return set(done_levels(path, retry_errors))


def append_rows(path: Path, rows: list) -> None:
    """Append all rows of one run with one write, then flush and fsync."""
    text = "".join(json.dumps(r) + "\n" for r in rows)
    prefix = ""
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                prefix = "\n"  # a crash left a partial line
    with open(path, "ab") as f:
        f.write((prefix + text).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def fmt_time(s):
    return f"{s / 3600:.2f}h" if s > 3600 else f"{s / 60:.1f}min"


def checkpoint_path(cfg) -> Path:
    """Epoch checkpoint of a fine-tuning run (repcov.train.fit_hf). Deleted when the run's rows are written."""
    from .train import checkpoint_dir
    return checkpoint_dir() / f"{run_key(cfg)}.pt"


def lock_file(path: Path):
    """Exclusive lock on path, held while the returned file is open; None if another process holds it.

    The operating system frees the lock when the process ends, also after a crash: no stale lock."""
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


MAX_ERRORS_IN_A_ROW = 5  # then the GPU or the environment is broken: stop, do not mark every run as failed


def run_grid(grid, out_path, datasets=None, device="auto", max_hours=None, root=None,
             timing=None, retry_errors=False, log=print):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_file(out_path.with_name(out_path.name + ".lock"))
    if lock is None:
        raise RuntimeError(f"another run writes to {out_path}. Stop it first, or wait until it ends.")
    try:
        return _run_grid(grid, out_path, datasets, device, max_hours, root, timing, retry_errors, log)
    finally:
        lock.close()


def _run_grid(grid, out_path, datasets, device, max_hours, root, timing, retry_errors, log):
    from .train import pick_device, setup_threads
    device = pick_device(device)
    setup_threads(device)
    runs = expand_grid(grid, only_datasets=datasets, root=root)
    avail = {}
    for _, cfg, _ in runs:
        d = cfg["dataset"]
        if d not in avail:
            avail[d] = dataset_available(d, root)
            if not avail[d]:
                log(f"WARNING: dataset '{d}' is missing in {data_root(root)}. Its runs are skipped.")
    done = done_levels(out_path, retry_errors)
    todo = []
    for n, c, corr in runs:
        miss = missing_levels(done, run_key(c), corr) if avail[c["dataset"]] else []
        if miss:
            todo.append((n, c, miss))  # only the missing corruption levels are run and written
    log(f"{len(runs)} runs in grid, {len(todo)} to do, device={device}")
    est = estimate_all(todo, timing, device, root) if timing else [60.0] * len(todo)
    t_start = time.time()
    ctx = None
    spent_est = spent_real = 0.0
    n_ok = n_err = in_a_row = 0
    for i, (name, cfg, corr) in enumerate(todo):
        if in_a_row >= MAX_ERRORS_IN_A_ROW:
            log(f"ERROR: stopped after {in_a_row} failed runs in a row. Fix the cause, then run again "
                f"with --retry-errors.")
            break
        if max_hours is not None and n_ok + n_err > 0 and (time.time() - t_start) / 3600 >= max_hours:
            log(f"Stopped: --max-hours {max_hours} reached.")
            break
        key = run_key(cfg)
        t0 = time.time()
        try:
            if ctx is None or ctx["name"] != cfg["dataset"]:
                ctx = None
                ctx = load_ctx(cfg["dataset"], root)
            n_used, zipf, out = execute(cfg, ctx, corr, device)
            rows = result_rows(cfg, ctx, key, n_used, zipf, out)
            n_ok += 1
            in_a_row = 0
        except Exception as exc:  # record the failure, go on
            rows = error_rows(cfg, ctx, key, corr, exc)
            n_err += 1
            in_a_row += 1
            log(f"ERROR in run {key[:8]} ({cfg['dataset']} {cfg['rep']} {cfg['model']}): {exc}")
        append_rows(out_path, rows)
        if rows and rows[0].get("status") != "error":
            checkpoint_path(cfg).unlink(missing_ok=True)
        took = time.time() - t0
        spent_est += est[i]
        spent_real += took
        ratio = spent_real / max(spent_est, 1e-9)
        eta = sum(est[i + 1:]) * ratio
        log(f"[{i + 1}/{len(todo)}] {name} {cfg['dataset']} {cfg['rep']} {cfg['model']} "
            f"{cfg['handling'] or '-'} f={cfg['train_frac']} s={cfg['seed']} "
            f"took {took:.1f}s | elapsed {fmt_time(time.time() - t_start)} | ETA {fmt_time(eta)}")
    log(f"Finished: {n_ok} ok, {n_err} errors.")
    return n_ok, n_err


def main(argv=None):
    import yaml
    root_dir = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Resumable grid runner.")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", default=None, help="comma-separated names")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--timing", default=str(root_dir / "configs" / "timing.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--blocks", default=None, help="comma-separated block names to run (default all)")
    a = ap.parse_args(argv)
    grid = yaml.safe_load(Path(a.grid).read_text(encoding="utf-8"))
    phases = {b.get("name"): b.get("phase") for b in grid["blocks"]}
    if a.blocks:
        keep = set(a.blocks.split(","))
        grid["blocks"] = [b for b in grid["blocks"] if b.get("name") in keep]
    timing = yaml.safe_load(Path(a.timing).read_text(encoding="utf-8"))
    only = a.datasets.split(",") if a.datasets else None
    if a.list:
        from .train import pick_device
        dev = a.device if a.device != "auto" else pick_device("auto")
        print_list(expand_grid(grid, only_datasets=only, root=a.data_root), timing, dev, a.data_root,
                   phases, load_registry())
        return
    if not a.out:
        ap.error("--out is required unless --list is used")
    n_ok, n_err = run_grid(grid, a.out, only, a.device, a.max_hours, a.data_root, timing, a.retry_errors)
    return 1 if (n_ok == 0 and n_err > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
