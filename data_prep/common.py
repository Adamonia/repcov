"""Shared helpers for the Tier C converters (uniform repcov format, see PROTOCOL.md section 2)."""
import json
import os
import random
import subprocess
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROCESSED = os.path.join(ROOT, "data", "processed")
SEED = 42
CAPS = {"train": 50000, "dev": 5000, "test": 10000}
DEV_FRACTION = 0.1
SPLITS = ("train", "dev", "test")


def fetch(url, dest):
    """Download url to dest with curl unless dest already exists and is not empty."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        subprocess.run(["curl", "-sSL", "--fail", "-o", dest, url], check=True, timeout=900)
    except subprocess.CalledProcessError:
        if os.path.exists(dest):
            os.remove(dest)
        raise
    return dest


def stratified_indices(labels, n, seed=SEED):
    """Return sorted indices of a stratified sample of size n.

    Each class gets floor(n * share) items; the leftover slots go to the classes
    with the largest fractional part (largest remainder). Sampling inside a
    class uses random.Random(seed), so the result is deterministic.
    """
    total = len(labels)
    if n >= total:
        return list(range(total))
    by_label = defaultdict(list)
    for i, lab in enumerate(labels):
        by_label[lab].append(i)
    labs = sorted(by_label)
    exact = {lab: n * len(by_label[lab]) / total for lab in labs}
    quota = {lab: int(exact[lab]) for lab in labs}
    left = n - sum(quota.values())
    order = sorted(labs, key=lambda lab: (-(exact[lab] - quota[lab]), lab))
    for lab in order[:left]:
        quota[lab] += 1
    rng = random.Random(seed)
    chosen = []
    for lab in labs:
        chosen.extend(rng.sample(by_label[lab], quota[lab]))
    return sorted(chosen)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "text": r["text"], "label": r["label"]}, ensure_ascii=False))
            f.write("\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_dataset(name, splits, meta):
    """Clean, split, cap and write one dataset.

    splits: dict with "train" and "test" (required) and "dev" (optional).
            Each value is a list of (id, text, label) tuples taken from the source.
    meta:   domain, task, source_url, license, citation, notes, and optional
            label_names and dev_origin.
    Returns the meta dict that was written to meta.json.
    """
    counts = {}
    rows = {}
    for split in SPLITS:
        if split not in splits:
            continue
        raw = splits[split]
        counts[f"{split}_raw"] = len(raw)
        kept = []
        for rid, text, label in raw:
            text = (text or "").strip()
            if not text:
                continue
            kept.append({"id": str(rid), "text": text, "label": str(label)})
        counts[f"{split}_empty_dropped"] = len(raw) - len(kept)
        rows[split] = kept

    if "test" not in rows:
        raise ValueError(f"{name}: no test split; the protocol 80/10/10 path is not implemented")

    # Train may contain the same text more than once: keep the first occurrence.
    seen = set()
    kept = []
    for r in rows["train"]:
        if r["text"] not in seen:
            seen.add(r["text"])
            kept.append(r)
    counts["train_internal_dup_dropped"] = len(rows["train"]) - len(kept)
    rows["train"] = kept

    # Dev texts that occur in train are dropped. Official or created dev alike.
    if "dev" in rows:
        train_texts = {r["text"] for r in rows["train"]}
        before = len(rows["dev"])
        rows["dev"] = [r for r in rows["dev"] if r["text"] not in train_texts]
        counts["dev_dup_dropped"] = before - len(rows["dev"])

    # Test texts that occur in train or dev are dropped.
    known = {r["text"] for r in rows["train"]}
    if "dev" in rows:
        known |= {r["text"] for r in rows["dev"]}
    before = len(rows["test"])
    rows["test"] = [r for r in rows["test"] if r["text"] not in known]
    counts["test_dup_dropped"] = before - len(rows["test"])

    # Dev: 10 % of train, stratified, seed 42, when there is no official dev.
    if "dev" not in rows:
        train = rows["train"]
        n_dev = round(DEV_FRACTION * len(train))
        dev_idx = set(stratified_indices([r["label"] for r in train], n_dev, SEED))
        rows["dev"] = [r for i, r in enumerate(train) if i in dev_idx]
        rows["train"] = [r for i, r in enumerate(train) if i not in dev_idx]
        meta["dev_origin"] = "created_seed42"
        counts["dev_carved_from_train"] = len(rows["dev"])
    else:
        meta.setdefault("dev_origin", "official")

    # Dev and test rows whose label never occurs in train are dropped.
    train_labels = {r["label"] for r in rows["train"]}
    for split in ("dev", "test"):
        before = len(rows[split])
        rows[split] = [r for r in rows[split] if r["label"] in train_labels]
        counts[f"{split}_label_not_in_train_dropped"] = before - len(rows[split])

    # Caps: stratified subsample, seed 42, applied after cleaning and dedup.
    for split in SPLITS:
        before_cap = len(rows[split])
        idx = stratified_indices([r["label"] for r in rows[split]], CAPS[split], SEED)
        rows[split] = [rows[split][i] for i in idx]
        counts[f"{split}_before_cap"] = before_cap
        counts[f"{split}_final"] = len(rows[split])

    for split in SPLITS:
        ids = [r["id"] for r in rows[split]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name}/{split}: duplicate ids")
        write_jsonl(os.path.join(PROCESSED, name, f"{split}.jsonl"), rows[split])

    all_labels = sorted({r["label"] for s in SPLITS for r in rows[s]})
    label_names = meta.get("label_names") or all_labels
    out = {
        "name": name,
        "domain": meta["domain"],
        "language": "en",
        "task": meta["task"],
        "n_classes": len(all_labels),
        "label_names": label_names,
        "source_url": meta["source_url"],
        "license": meta["license"],
        "citation": meta["citation"],
        "split_origin": meta.get("split_origin", "official"),
        "dev_origin": meta["dev_origin"],
        "n_train": len(rows["train"]),
        "n_dev": len(rows["dev"]),
        "n_test": len(rows["test"]),
        "caps": CAPS,
        "counts": counts,
        "notes": meta["notes"],
    }
    os.makedirs(os.path.join(PROCESSED, name), exist_ok=True)
    with open(os.path.join(PROCESSED, name, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"{name}: train={out['n_train']} dev={out['n_dev']} test={out['n_test']} classes={out['n_classes']}")
    return out
