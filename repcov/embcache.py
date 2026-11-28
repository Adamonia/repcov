"""Disk cache for frozen sentence embeddings (P2).

One file per (dataset, model, split, corruption level). Corrupted test sets also depend on the seed.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np


def cache_dir() -> Path:
    env = os.environ.get("REPCOV_CACHE")
    base = Path(env) if env else Path(__file__).resolve().parents[1] / "cache"
    return base / "emb"


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def folder(dataset: str, model_id: str) -> Path:
    return cache_dir() / slug(dataset) / slug(model_id)


def file_stem(split: str, rho: float, seed: int) -> str:
    return f"{split}_rho{rho:g}" + (f"_seed{seed}" if rho > 0 else "")


def read_info(dataset: str, model_id: str) -> dict:
    p = folder(dataset, model_id) / "info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def update_info(dataset: str, model_id: str, **kw) -> dict:
    info = read_info(dataset, model_id)
    for k, v in kw.items():
        if isinstance(v, dict):
            info.setdefault(k, {}).update(v)
        else:
            info[k] = v
    p = folder(dataset, model_id) / "info.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(info), encoding="utf-8")
    os.replace(tmp, p)
    return info


def load_or_embed(dataset, model_id, split, rho, seed, n_docs, embed_fn):
    """Return (embeddings, seconds). embed_fn() -> embeddings is called only on a cache miss."""
    f = folder(dataset, model_id)
    f.mkdir(parents=True, exist_ok=True)
    stem = file_stem(split, rho, seed)
    path = f / f"{stem}.npy"
    if path.is_file():
        x = np.load(path)
        sec = read_info(dataset, model_id).get("seconds", {}).get(stem)
        if x.shape[0] == n_docs and sec is not None:
            return x, sec
    t0 = time.perf_counter()
    x = embed_fn()
    sec = time.perf_counter() - t0
    tmp = f / f"{stem}.tmp.npy"
    np.save(tmp, x)
    os.replace(tmp, path)
    update_info(dataset, model_id, seconds={stem: sec})
    return x, sec
