"""Convert the 13 Hugging Face datasets in data/registry.yaml to the uniform format.

Run from the project root:
    python data_prep/huggingface_datasets.py
    python data_prep/huggingface_datasets.py --only fin_tweets_topic,lex_scotus
    python data_prep/huggingface_datasets.py --force        (rebuild datasets that already have meta.json)

Each dataset is loaded with the datasets library. Labels become strings, text is the
text_fields joined with ". ". Cleaning, dedup against train, dev carve, caps and
validation come from common.build_dataset, the same code as the GitHub converters.
A dataset that fails is logged in data/processed/HF_FAILED.md and skipped.
"""
import argparse
import datetime
import html
import json
import os
import re
import sys
import traceback
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common  # noqa: E402

REGISTRY_PATH = os.path.join(ROOT, "data", "registry.yaml")
SEED = common.SEED

# Dataset-specific rules from the registry notes.
MIN_TRAIN_PER_CLASS = {"arxiv_abstracts_single": 50}          # drop classes with fewer train rows
JUNK_LABEL_MARKERS = {"drug_reviews": ["</span>", "users found this comment helpful"]}
TOP_N_LABELS = {"drug_reviews": 20}                           # keep the 20 most frequent conditions
STRIP_HTML = {"so_quality"}                                   # Body contains HTML
COMMA_MULTI_LABEL = {"cve_cwe"}                           # string labels with commas are multi-label only here

PATH_RE = re.compile(r"^(\w+)\[(\w+)=([^\]]+)\]\.(\w+)$")     # for example messages[role=user].content
FAILED_NAME = "HF_FAILED.md"


def log(msg):
    print(msg, flush=True)


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def short_error(exc):
    msg = f"{type(exc).__name__}: {exc}"
    return " ".join(msg.split()).replace("|", "/")[:300]


def default_loader(hf_id, config, revision):
    """Load all splits with the datasets library. Scripts are not used: see registry notes."""
    from datasets import load_dataset  # imported here so a missing package is logged per dataset

    return load_dataset(hf_id, name=config, revision=revision)


def get_value(row, path):
    """Read a column, or a nested value such as messages[role=user].content."""
    m = PATH_RE.match(path)
    if not m:
        return row.get(path)
    col, key, wanted, field = m.groups()
    for item in row.get(col) or []:
        if isinstance(item, dict) and str(item.get(key)) == wanted:
            return item.get(field)
    return None


def text_of(row, fields, strip_html):
    parts = []
    for path in fields:
        value = get_value(row, path)
        if value is None:
            continue
        if isinstance(value, list):
            value = " ".join(str(v) for v in value if v is not None)
        value = str(value)
        if strip_html:
            value = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())
        value = value.strip()
        if value:
            parts.append(value)
    return ". ".join(parts)


def feature_names(dset, label_field):
    """Names of a ClassLabel column, or None."""
    features = getattr(dset, "features", None) or {}
    feat = features.get(label_field) if hasattr(features, "get") else None
    names = getattr(feat, "names", None)
    return list(names) if isinstance(names, list) and names else None


def label_of(row, entry, feat_names):
    """Return (label string, None) or (None, drop reason)."""
    raw = get_value(row, entry["label_field"])
    if isinstance(raw, list):                       # multi-label source: keep one-element rows
        if len(raw) != 1:
            return None, "not_single_label"
        raw = raw[0]
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, "missing_label"
    if isinstance(raw, bool):                       # check before int: bool is a subclass of int
        return str(raw), None
    if isinstance(raw, int):
        if raw < 0:
            return None, "label_minus_one"
        names = feat_names or (entry.get("label_names") if isinstance(entry.get("label_names"), list) else None)
        if names:
            if raw >= len(names):
                return None, "label_out_of_range"
            return str(names[raw]), None
        return str(raw), None
    text = str(raw).strip()
    if entry.get("name") in COMMA_MULTI_LABEL and "," in text:   # comma-separated multi-label string (CVE to CWE)
        return None, "not_single_label"
    return text, None


def convert_split(dset, entry, split, drops, feat_names=None):
    """Return a list of (id, text, label) tuples for one split, with drop counts in drops.

    feat_names: ClassLabel names shared by all splits of the dataset (so every split maps ints the same way).
    """
    strip = entry["name"] in STRIP_HTML
    cols = dset.to_dict()
    out = []
    for i in range(len(dset)):
        row = {k: v[i] for k, v in cols.items()}
        label, reason = label_of(row, entry, feat_names)
        text = None
        if reason is None:
            text = text_of(row, entry["text_fields"], strip)
            if not text:
                reason = "empty_text"
        if reason is not None:
            drops[f"{split}.{reason}"] += 1
            continue
        out.append((f"{split}-{i}", text, label))
    return out


def apply_special(name, rows, drops):
    """Rules from the registry notes that apply to one dataset only."""
    markers = JUNK_LABEL_MARKERS.get(name)
    if markers:
        for split in list(rows):
            kept = []
            for item in rows[split]:
                if any(m in item[2] for m in markers):
                    drops[f"{split}.junk_label"] += 1
                else:
                    kept.append(item)
            rows[split] = kept
    top_n = TOP_N_LABELS.get(name)
    if top_n:
        counts = Counter(item[2] for item in rows["train"])
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        keep = {lab for lab, _ in ranked[:top_n]}
        _keep_labels(rows, keep, drops, "not_top_label")
    minimum = MIN_TRAIN_PER_CLASS.get(name)
    if minimum:
        counts = Counter(item[2] for item in rows["train"])
        keep = {lab for lab, c in counts.items() if c >= minimum}
        _keep_labels(rows, keep, drops, "class_under_min_train")


def _keep_labels(rows, keep, drops, reason):
    for split in list(rows):
        kept = []
        for item in rows[split]:
            if item[2] in keep:
                kept.append(item)
            else:
                drops[f"{split}.{reason}"] += 1
        rows[split] = kept


def split_80_10_10(rows):
    """Stratified 80/10/10 split, seed 42. Returns (train, dev, test)."""
    labels = [r[2] for r in rows]
    n = len(rows)
    test_pos = common.stratified_indices(labels, round(0.1 * n), SEED)
    test_set = set(test_pos)
    rest = [i for i in range(n) if i not in test_set]
    dev_pos = set(common.stratified_indices([labels[i] for i in rest], round(0.1 * n), SEED))
    dev_set = {rest[p] for p in dev_pos}
    train = [rows[i] for i in rest if i not in dev_set]
    dev = [rows[i] for i in sorted(dev_set)]
    test = [rows[i] for i in test_pos]
    return train, dev, test


def resolve_split(value, keys):
    return value if isinstance(value, str) and value in keys else None


def citation_of(entry):
    paper = entry.get("paper")
    if not paper:
        return f"No paper listed in data/registry.yaml. Source: {entry.get('verified_url')}"
    parts = [paper.get("authors"), paper.get("title"), paper.get("venue"), str(paper.get("year"))]
    text = ". ".join(str(p) for p in parts if p)
    ident = paper.get("doi_or_anthology_id")
    if ident:
        text += f". doi or anthology id: {ident}"
    return text


def convert_one(entry, loader):
    name = entry["name"]
    hf_id = entry["hf_id"]
    notes = str(entry.get("notes") or "")
    revision = "refs/convert/parquet" if "refs/convert/parquet" in notes else None
    cfg = entry.get("hf_config")
    if cfg is not None and str(cfg).strip() in ("", "null", "None"):
        cfg = None
    try:
        ds = loader(hf_id, cfg, revision)
    except Exception:
        if cfg != "default":
            raise
        log(f"  {name}: config 'default' did not load, retrying without a config name")
        ds = loader(hf_id, None, revision)

    keys = list(ds.keys())
    splits = entry.get("splits") or {}
    train_key = resolve_split(splits.get("train"), keys) or ("train" if "train" in keys else None)
    dev_key = resolve_split(splits.get("dev"), keys)
    test_key = resolve_split(splits.get("test"), keys)
    if train_key is None:
        raise ValueError(f"no train split; the repo has splits {keys}")

    drops = Counter()
    feat_names = None
    for key in (train_key, dev_key, test_key):
        if key is not None and feat_names is None:
            feat_names = feature_names(ds[key], entry["label_field"])
    rows = {"train": convert_split(ds[train_key], entry, "train", drops, feat_names)}
    if dev_key is not None and dev_key != train_key:
        rows["dev"] = convert_split(ds[dev_key], entry, "dev", drops, feat_names)
    if test_key is not None:
        rows["test"] = convert_split(ds[test_key], entry, "test", drops, feat_names)
    apply_special(name, rows, drops)
    if not rows["train"]:
        raise ValueError("no train rows left after the filters")

    if test_key is not None:
        split_origin = "official"
        dev_origin = "official" if "dev" in rows else None
    else:
        # No test split: 80/10/10 of train (plus official dev when present), seed 42.
        pool = rows["train"] + rows.get("dev", [])
        train, dev, test = split_80_10_10(pool)
        rows = {"train": train, "dev": dev, "test": test}
        split_origin = "created_seed42"
        dev_origin = "created_seed42"

    meta = {
        "domain": str(entry.get("domain", "")),
        "task": "single-label text classification",
        "source_url": str(entry.get("verified_url") or f"https://huggingface.co/datasets/{hf_id}"),
        "license": str(entry.get("license")),
        "citation": citation_of(entry),
        "notes": f"{entry.get('notes') or ''} Converted by data_prep/huggingface_datasets.py from {hf_id}.".strip(),
        "split_origin": split_origin,
    }
    if dev_origin:
        meta["dev_origin"] = dev_origin
    common.build_dataset(name, rows, meta)

    path = os.path.join(common.PROCESSED, name, "meta.json")
    with open(path, encoding="utf-8") as f:
        out = json.load(f)
    out["language"] = str(entry.get("language", out["language"]))
    out["registry_name"] = name
    out["hf_id"] = hf_id
    out["hf_config"] = cfg
    out["revision"] = revision
    out["text_fields"] = entry.get("text_fields")
    out["label_field"] = entry.get("label_field")
    out["dates_written"] = False   # common.write_jsonl keeps id, text and label only
    out["hf_drops"] = dict(sorted(drops.items()))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_previous_rows(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.startswith("| ") or line.startswith("| name"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0]:
                rows[cells[0]] = line
    return rows


def write_failures(path, attempted, failed):
    rows = read_previous_rows(path)
    for name in attempted:
        rows.pop(name, None)
    for name, hf_id, err in failed:
        rows[name] = f"| {name} | {hf_id} | {err} |"
    lines = [
        "# Conversion failures (data_prep/huggingface_datasets.py)",
        "",
        f"Last run: {now_iso()}",
        "",
        "Failed datasets are skipped. Run data_prep/huggingface_datasets.py again to retry them.",
        "",
        "| name | hf_id | error |",
        "|---|---|---|",
    ]
    lines.extend(rows[k] for k in sorted(rows))
    if not rows:
        lines.append("")
        lines.append("No failures recorded.")
    lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def run_entries(entries, loader, force):
    """Convert each entry. Returns (names that are built, list of (name, hf_id, error))."""
    ok, failed, attempted = [], [], []
    for entry in entries:
        name = entry["name"]
        meta_path = os.path.join(common.PROCESSED, name, "meta.json")
        if os.path.exists(meta_path) and not force:
            log(f"skip {name}: already built (use --force to rebuild)")
            ok.append(name)
            continue
        if os.path.exists(meta_path):
            os.remove(meta_path)
        attempted.append(name)
        log(f"building {name} from {entry.get('hf_id')} ...")
        try:
            convert_one(entry, loader)
            log(f"done {name}")
            ok.append(name)
        except Exception as exc:  # one bad dataset must not stop the run
            log(f"FAILED {name}: {short_error(exc)}")
            log(traceback.format_exc())
            failed.append((name, entry.get("hf_id", ""), short_error(exc)))
    return ok, failed, attempted


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert the Hugging Face datasets from data/registry.yaml.")
    ap.add_argument("--registry", default=REGISTRY_PATH)
    ap.add_argument("--out", default=common.PROCESSED)
    ap.add_argument("--only", default="", help="comma-separated dataset names")
    ap.add_argument("--force", action="store_true", help="rebuild datasets that already exist")
    args = ap.parse_args(argv)

    import yaml

    with open(args.registry, encoding="utf-8") as f:
        registry = yaml.safe_load(f)
    entries = registry.get("datasets") or []
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        known = {e["name"] for e in entries}
        for name in wanted:
            if name not in known:
                log(f"warning: {name} is not in the registry")
        entries = [e for e in entries if e["name"] in set(wanted)]

    common.PROCESSED = os.path.abspath(args.out)
    os.makedirs(common.PROCESSED, exist_ok=True)
    ok, failed, attempted = run_entries(entries, default_loader, args.force)
    write_failures(os.path.join(common.PROCESSED, FAILED_NAME), attempted, failed)
    log(f"summary: {len(ok)} datasets ready, {len(failed)} failed in this run (see {FAILED_NAME})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
