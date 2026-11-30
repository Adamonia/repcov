"""Save the weights of every trained model, for later weight-space experiments (for example Scalpel).

Folder: REPCOV_WEIGHTS, default %LOCALAPPDATA%\\repcov\\weights on Windows (local disk, outside OneDrive),
~/.repcov/weights elsewhere. One folder per run: <root>/<dataset>/<run_key>/ with run.json (config,
architecture, metrics) and the weight files. Torch weights are stored as safetensors in float16 by default
(REPCOV_WEIGHTS_DTYPE=float32 keeps float32). Word models also get vocab.json (token -> row) and rows.npz
(per row: train count, trained flag, random flag), so untrained rows can be found later.

Saving never stops a run. Errors are printed. Saving is skipped when the disk has less than
REPCOV_WEIGHTS_MIN_FREE_GB (default 50) free. REPCOV_SAVE_WEIGHTS=0 turns saving off (the timing benchmark).
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np


def root() -> Path:
    r = os.environ.get("REPCOV_WEIGHTS")
    if r:
        return Path(r)
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "repcov" / "weights" if base else Path.home() / ".repcov" / "weights"


def enabled() -> bool:
    return os.environ.get("REPCOV_SAVE_WEIGHTS", "1") != "0"


def _dtype():
    import torch
    return torch.float32 if os.environ.get("REPCOV_WEIGHTS_DTYPE", "float16") == "float32" else torch.float16


def _save(cfg: dict, key: str, kind: str, write_fn, meta: dict | None = None):
    """Write one run folder atomically (tmp folder, then rename).
    Returns {weights_path, weights_mb} for the result row, or {} when nothing was saved."""
    if not enabled():
        return {}
    try:
        base = root()
        base.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(base).free / 1e9
        if free_gb < float(os.environ.get("REPCOV_WEIGHTS_MIN_FREE_GB", "50")):
            print("[weights] not saved: only %.0f GB free on %s" % (free_gb, base), flush=True)
            return {}
        d = base / cfg["dataset"] / key
        tmp = d.with_name(d.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        write_fn(tmp)
        info = dict(run_key=key, kind=kind, config=cfg, **(meta or {}))
        (tmp / "run.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        mb = sum(f.stat().st_size for f in d.iterdir()) / 1e6
        return dict(weights_path=str(d), weights_mb=round(mb, 2))
    except Exception as e:  # saving must never stop the experiment
        print("[weights] save failed for %s: %r" % (key, e), flush=True)
        return {}


def _state_dict_file(model, path: Path):
    from safetensors.torch import save_file
    dt = _dtype()
    sd = {k: (v.detach().to("cpu").to(dt) if v.is_floating_point() else v.detach().to("cpu")).contiguous()
          for k, v in model.state_dict().items()}
    save_file(sd, str(path))


def save_word_model(cfg, key, model, vocab, train_counter, arch: dict, metrics: dict):
    """Scratch word-level model (pool, CNN, Transformer, subword pool) right after training."""
    def write(d: Path):
        _state_dict_file(model, d / "model.safetensors")
        (d / "vocab.json").write_text(json.dumps(vocab.stoi, ensure_ascii=False), encoding="utf-8")
        counts = np.zeros(vocab.n_rows, dtype=np.int64)
        for w, r in vocab.stoi.items():
            counts[r] = train_counter.get(w, 0)
        np.savez_compressed(d / "rows.npz", train_count=counts, trained=vocab.trained,
                            random=vocab.row_random(), frozen_rows=np.asarray(vocab.frozen_rows, dtype=np.int64))
        if getattr(vocab, "types", None):
            (d / "types.json").write_text(json.dumps(vocab.types, ensure_ascii=False), encoding="utf-8")
    return _save(cfg, key, "scratch_word", write, dict(arch=arch, metrics=metrics))


def save_bpe_model(cfg, key, model, tok, arch: dict, metrics: dict):
    def write(d: Path):
        _state_dict_file(model, d / "model.safetensors")
        tok.save(str(d / "tokenizer.json"))
    return _save(cfg, key, "scratch_bpe", write, dict(arch=arch, metrics=metrics))


def save_hf_model(cfg, key, model, tok, metrics: dict):
    def write(d: Path):
        model.to(_dtype()).save_pretrained(str(d), safe_serialization=True)
        tok.save_pretrained(str(d))
    return _save(cfg, key, "finetune", write, dict(metrics=metrics))


def save_sklearn(cfg, key, kind: str, objects: dict, metrics: dict, extra: dict | None = None):
    """Sparse models (vectorizer, tf-idf, classifier) and frozen-embedding LR heads."""
    def write(d: Path):
        import joblib
        joblib.dump(objects, d / "model.joblib", compress=3)
    return _save(cfg, key, kind, write, dict(metrics=metrics, **(extra or {})))
