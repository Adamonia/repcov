"""Load processed datasets (PROTOCOL section 2)."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np

SPLITS = ("train", "dev", "test")


class DatasetMissing(FileNotFoundError):
    """Raised when a processed dataset folder is not complete."""


def data_root(root=None) -> Path:
    """Folder with one sub-folder per dataset."""
    if root is not None:
        return Path(root)
    env = os.environ.get("REPCOV_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "processed"


def dataset_available(name: str, root=None) -> bool:
    folder = data_root(root) / name
    needed = [folder / f"{s}.jsonl" for s in SPLITS] + [folder / "meta.json"]
    return all(p.is_file() for p in needed)


def read_jsonl(path) -> list[dict]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def load_dataset(name: str, root=None) -> dict:
    """Return {"meta": dict, "train": [doc], "dev": [doc], "test": [doc]}.

    A shift dataset (data_prep/shifts.py) also has test_in.jsonl, the in-domain test set of the source:
    then "test_in" is in the result too."""
    if not dataset_available(name, root):
        raise DatasetMissing(f"dataset '{name}' not found in {data_root(root)}")
    folder = data_root(root) / name
    with open(folder / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    out = {"meta": meta}
    for s in SPLITS:
        out[s] = read_jsonl(folder / f"{s}.jsonl")
    if (folder / "test_in.jsonl").is_file():
        out["test_in"] = read_jsonl(folder / "test_in.jsonl")
    return out


def label_index(ds: dict) -> dict:
    """Map label string to integer. Order follows meta label_names."""
    seen = {d["label"] for s in SPLITS + ("test_in",) for d in ds.get(s, [])}
    names = [str(x) for x in ds["meta"].get("label_names") or []]
    if not set(names) >= seen:
        names = names + sorted(seen - set(names))
    return {n: i for i, n in enumerate(names)}


def stratified_indices(labels, frac: float, seed: int) -> np.ndarray:
    """Sorted indices of a stratified subsample. At least one doc per label."""
    labels = np.asarray(labels)
    if frac >= 1.0:
        return np.arange(len(labels))
    rng = np.random.RandomState(seed)
    keep = []
    for lab in sorted(set(labels.tolist())):
        idx = np.where(labels == lab)[0]
        k = max(1, int(round(frac * len(idx))))
        keep.extend(rng.permutation(idx)[:k].tolist())
    return np.array(sorted(keep))


def filter_available(names, root=None) -> list[str]:
    """Keep datasets that exist. Warn about the others."""
    ok = []
    for n in names:
        if dataset_available(n, root):
            ok.append(n)
        else:
            warnings.warn(f"WARNING: dataset '{n}' is missing in {data_root(root)}. It is skipped.")
    return ok
