"""Real-word control I3R: score the trained models again on test texts with real out-of-domain words.

The pseudo-word corruption I3 replaces test words with random letter strings. I3R replaces the SAME
positions with real words from other domains (repcov.realword). The trained model does not change:

  - scratch word, BPE and fine-tuned models: the saved weights are loaded (repcov.weights), no training;
  - sparse and frozen-embedding models have no saved weights; they are trained again with the same
    config and seed. This is cheap (CPU or a logistic regression on cached embeddings).

Every run is scored at rho = 0, 0.1 and 0.2. The rho = 0 score must equal the macro-F1 of the original row
(up to float16 rounding of the saved weights); the analysis checks this. The rows have the schema of the
grid results plus corruption_kind = "real" and source_run_key.

Usage: python -m repcov.score_real_words --results runs [--kind real|fresh] [--out ...] [--families ...]
       [--datasets ...] [--limit N] [--per-cell K] [--full-only]
The article uses --full-only --per-cell 1: one run per cell (dataset, family, representation, model,
handling, initial scale, heads, BPE vocabulary) on the full training set, chosen with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

CORR = [0.0, 0.1, 0.2]
# --kind fresh: the pseudo-word corruption I3 again, with one new random draw (seed FRESH_SEED) that is
# the same for every model. It gives a robustness label on perturbations that the original scores never
# saw, and all seeds of a configuration are compared on the same texts. Only rho = 0.2 is scored: the
# clean score is in the grid row.
FRESH_SEED = 1000
FRESH_CORR = [0.2]
SOURCE_FILES = ("grid_scratch.jsonl", "grid_pretrained.jsonl", "grid_sparse.jsonl", "grid_scale.jsonl")
FAMILIES = ("sparse", "scratch", "bpe", "pretrained", "frozen")

_state = dict(path=None, words=None, skip=0)


# ------------------------------------------------------------------ patches

def _patch(kind="real"):
    """Replace training by loading, and the pseudo-word corruption by the real-word corruption or a
    fresh pseudo-word draw."""
    os.environ["REPCOV_SAVE_WEIGHTS"] = "0"
    from . import models, run, train
    from .realword import corrupt_docs_real

    from .textproc import corrupt_docs

    def corrupt(docs, rho, seed, forbidden):
        if kind == "fresh":
            return corrupt_docs(docs, rho, FRESH_SEED, forbidden)
        return corrupt_docs_real(docs, rho, seed, _state["words"])
    run.corrupt_docs = corrupt

    # Frozen embeddings of corrupted test texts are cached by (split, rho, seed): keep the real-word
    # embeddings in other files, so the pseudo-word cache is neither used nor overwritten.
    from . import embcache
    orig_stem = embcache.file_stem

    def file_stem(split, rho, seed):
        s = orig_stem(split, rho, seed)
        return s + "_" + ("realword" if kind == "real" else "fresh") if split == "test" and rho > 0 else s
    embcache.file_stem = file_stem

    orig_fit_scratch, orig_fit_hf = train.fit_scratch, train.fit_hf
    orig_train_bpe, orig_load_hf = models.train_bpe, models.load_hf_classifier

    def fit_scratch(model, *a, vocab=None, device="cpu", **k):
        if _state["path"] is None:  # no saved weights: train
            return orig_fit_scratch(model, *a, vocab=vocab, device=device, **k)
        from safetensors.torch import load_file
        sd = load_file(str(Path(_state["path"]) / "model.safetensors"))
        ref = model.state_dict()
        model.load_state_dict({n: v.to(ref[n].dtype) for n, v in sd.items()}, strict=True)
        train.prepare(model, vocab, device)
        return dict(best_epoch=None, epochs_run=None, train_time_s=None, best_dev_f1=None, peak_mem_mb=None)

    def train_bpe(texts, vocab_size):
        if _state["path"] is None:
            return orig_train_bpe(texts, vocab_size)
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(Path(_state["path"]) / "tokenizer.json"))

    def load_hf_classifier(model_path, n_classes):
        if _state["path"] is None:
            return orig_load_hf(model_path, n_classes)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(_state["path"], use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(_state["path"]).float()
        return model, tok

    def fit_hf(model, *a, device="cpu", **k):
        if _state["path"] is None:
            return orig_fit_hf(model, *a, device=device, **k)
        model.to(device)
        return dict(best_epoch=None, epochs_run=None, train_time_s=None, best_dev_f1=None,
                    peak_mem_mb=None, n_params=sum(p.numel() for p in model.parameters()))

    train.fit_scratch, train.fit_hf = fit_scratch, fit_hf

    # With saved weights, the train and dev ids are not needed (no training): the first two encode calls
    # of a run (train, dev) return empty lists. The test texts are encoded as before.
    orig_encode_all, orig_bpe_ids = run.encode_all, models.bpe_ids

    def encode_all(vocab, toks, max_len):
        if _state["skip"] > 0:
            _state["skip"] -= 1
            return []
        return orig_encode_all(vocab, toks, max_len)

    def bpe_ids(tok, texts, max_len=256):
        if _state["skip"] > 0:
            _state["skip"] -= 1
            return []
        return orig_bpe_ids(tok, texts, max_len)
    run.encode_all, models.bpe_ids = encode_all, bpe_ids
    models.train_bpe, models.load_hf_classifier = train_bpe, load_hf_classifier


# ------------------------------------------------------------------ run list

def source_runs(results: Path, families=FAMILIES, datasets=None) -> list[dict]:
    """One clean (rho = 0) row per run_key from the grid files. Neural families need saved weights."""
    out = {}
    for name in SOURCE_FILES:
        p = results / name
        if not p.is_file():
            continue
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("status", "ok") != "ok" or r.get("corruption") not in (0, 0.0):
                continue
            fam = r.get("rep_family")
            if fam not in families or (datasets and r["dataset"] not in datasets):
                continue
            if fam in ("scratch", "bpe", "pretrained") and not r.get("weights_path"):
                continue
            if fam in ("scratch", "bpe", "pretrained") and r.get("device") not in ("cuda", None):
                continue
            out.setdefault(r["run_key"], r)
    return sorted(out.values(), key=lambda r: (r["dataset"], r["rep_family"], r["run_key"]))


def per_cell(rows: list[dict], k: int) -> list[dict]:
    """At most k runs per (dataset, family, rep, model, handling, init), chosen with a fixed seed."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["rep_family"], r["rep"], r["model"], r.get("handling"),
                r.get("emb_init_std"), r.get("heads"), r.get("bpe_vocab"))].append(r)
    keep = []
    for g in groups.values():
        g = sorted(g, key=lambda r: r["run_key"])
        keep += g if len(g) <= k else random.Random(0).sample(g, k)
    return sorted(keep, key=lambda r: (r["dataset"], r["rep_family"], r["run_key"]))


def done_keys(out: Path) -> set:
    if not out.is_file():
        return set()
    keys = set()
    for line in open(out, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("status") == "ok":
            keys.add(r["source_run_key"])
    return keys


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="runs")
    ap.add_argument("--kind", choices=["real", "fresh"], default="real")
    ap.add_argument("--out", default=None, help="default runs/grid_real_words.jsonl or runs_fresh.jsonl")
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--per-cell", type=int, default=0, help="at most K runs per cell (0 = all)")
    ap.add_argument("--full-only", action="store_true", help="only runs on the full training set, no cap")
    ap.add_argument("--limit", type=int, default=0, help="stop after N runs (a test)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--list", action="store_true", help="only print the counts")
    a = ap.parse_args(argv)

    a.out = a.out or str(Path(a.results) / ("grid_real_words.jsonl" if a.kind == "real" else "runs_fresh.jsonl"))
    corr = CORR if a.kind == "real" else FRESH_CORR
    rows = source_runs(Path(a.results), tuple(a.families), a.datasets)
    if a.full_only:
        rows = [r for r in rows if r.get("train_frac") == 1.0 and r.get("vocab_cap") is None]
    if a.per_cell:
        rows = per_cell(rows, a.per_cell)
    out = Path(a.out)
    done = done_keys(out)
    todo = [r for r in rows if r["run_key"] not in done]
    counts = defaultdict(int)
    for r in todo:
        counts[(r["rep_family"], r["model"])] += 1
    print(f"{len(rows)} runs, {len(done)} done, {len(todo)} to do:", dict(counts), flush=True)
    if a.list:
        return 0
    if a.limit:
        todo = todo[:a.limit]
    from . import run
    from .realword import lexicon
    from .train import pick_device, setup_threads
    _patch(a.kind)
    device = pick_device(a.device)
    setup_threads(device)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx, t_start, n_err = None, time.time(), 0
    for i, src in enumerate(todo):
        cfg = json.loads(src["config_json"])
        t0 = time.time()
        try:
            if ctx is None or ctx["name"] != cfg["dataset"]:
                ctx = run.load_ctx(cfg["dataset"])
                if a.kind == "real":
                    _state["words"] = [w for w, _, _ in lexicon(cfg["dataset"])["words"]]
            _state["path"] = src.get("weights_path") or None
            _state["skip"] = 2 if _state["path"] and src["rep_family"] in ("scratch", "bpe") else 0
            n_used, zipf, res = run.execute(cfg, ctx, corr, device)
            new = run.result_rows(cfg, ctx, src["run_key"], n_used, zipf, res)
            status = "ok"
        except Exception as exc:  # record and go on
            new = run.error_rows(cfg, ctx, src["run_key"], corr, exc)
            status, n_err = "error", n_err + 1
            print(f"ERROR {src['run_key'][:8]} {cfg['dataset']} {cfg['rep']} {cfg['model']}: {exc}", flush=True)
        for row in new:
            row.update(corruption_kind=a.kind, source_run_key=src["run_key"],
                       source_macro_f1=src.get("macro_f1"), weights_path=src.get("weights_path"))
        with open(out, "a", encoding="utf-8") as f:
            for row in new:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        el = time.time() - t_start
        eta = el / (i + 1) * (len(todo) - i - 1)
        print(f"[{i + 1}/{len(todo)}] {status} {cfg['dataset']} {cfg['rep']} {cfg['model']} "
              f"{cfg.get('handling') or '-'} took {time.time() - t0:.1f}s | ETA {run.fmt_time(eta)}", flush=True)
    print(f"Finished: {len(todo) - n_err} ok, {n_err} errors.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
