"""Build the 9 datasets from GitHub sources and write data/processed/INDEX.md.

Run from any directory:  python -I data_prep/github_datasets.py
Downloads go to data/raw/ (skipped when present). Steps: convert, validate, index.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import textgcn  # noqa: E402
import pubmed_rct  # noqa: E402
import medical_abstracts  # noqa: E402
import ag_news  # noqa: E402
import so20  # noqa: E402

LICENSE_SHORT = {
    "20ng": "unclear, check",
    "r8": "unclear, check",
    "r52": "unclear, check",
    "ohsumed": "unclear, check",
    "mr": "unclear, check",
    "pubmed20k_rct": "unclear, check",
    "medical_abstracts": "CC BY-SA 3.0",
    "ag_news": "unclear, check",
    "so20": "CC BY-NC 4.0",
}


def validate(name):
    problems = []
    labels_by_split = {}
    words = 0
    n_texts = 0
    for split in common.SPLITS:
        path = os.path.join(common.PROCESSED, name, f"{split}.jsonl")
        rows = common.read_jsonl(path)  # raises if a line does not parse
        labels = set()
        for r in rows:
            if set(r) != {"id", "text", "label"}:
                problems.append(f"{split}: bad keys {sorted(r)}")
                break
            if not isinstance(r["id"], str) or not isinstance(r["label"], str) or not isinstance(r["text"], str):
                problems.append(f"{split}: non-string field")
                break
            if not r["text"].strip():
                problems.append(f"{split}: empty text id={r['id']}")
                break
            labels.add(r["label"])
            words += len(r["text"].split())
            n_texts += 1
        labels_by_split[split] = labels
    missing = labels_by_split["test"] - labels_by_split["train"]
    if missing:
        problems.append(f"test labels not in train: {sorted(missing)}")
    dev_missing = labels_by_split["dev"] - labels_by_split["train"]
    if dev_missing:
        problems.append(f"dev labels not in train: {sorted(dev_missing)}")
    with open(os.path.join(common.PROCESSED, name, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    for split in common.SPLITS:
        n = len(common.read_jsonl(os.path.join(common.PROCESSED, name, f"{split}.jsonl")))
        if n != meta[f"n_{split}"]:
            problems.append(f"meta n_{split}={meta[f'n_{split}']} but file has {n}")
    mean_words = words / n_texts if n_texts else 0.0
    return problems, mean_words, meta


def write_index(rows):
    lines = [
        "# datasets (raw GitHub)",
        "",
        "Built by `data_prep/github_datasets.py`. Splits: train, dev, test in `<name>/*.jsonl`.",
        "Mean words per text is computed over all three splits after caps.",
        "",
        "| name | n_train | n_dev | n_test | n_classes | mean words per text | domain | license |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['n_train']} | {r['n_dev']} | {r['n_test']} | {r['n_classes']} | "
            f"{r['mean_words']:.1f} | {r['domain']} | {r['license']} |"
        )
    lines.append("")
    lines.append("License values: `unclear, check` means the repository states no license. See each meta.json for details.")
    lines.append("")
    path = os.path.join(common.PROCESSED, "INDEX.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return path


def main():
    os.makedirs(common.PROCESSED, exist_ok=True)
    built = []
    for mod in (textgcn, pubmed_rct, medical_abstracts, ag_news):
        built.extend(mod.build_all() if hasattr(mod, "build_all") else [mod.build()])
    # so20 reads a zip under data/raw/so20_check_7z, which is not part of the repository.
    if os.path.exists(so20.ZIP_PATH):
        built.append(so20.build())
    else:
        print(f"skip so20: source zip not found ({so20.ZIP_PATH}); build it where the zip exists")
    rows = []
    all_problems = {}
    for m in built:
        name = m["name"]
        problems, mean_words, meta = validate(name)
        all_problems[name] = problems
        rows.append({
            "name": name, "n_train": meta["n_train"], "n_dev": meta["n_dev"], "n_test": meta["n_test"],
            "n_classes": meta["n_classes"], "mean_words": mean_words, "domain": meta["domain"],
            "license": LICENSE_SHORT[name],
        })
    rows.sort(key=lambda r: r["name"])
    path = write_index(rows)
    print(f"wrote {path}")
    bad = {k: v for k, v in all_problems.items() if v}
    print("validation: " + ("all checks passed" if not bad else json.dumps(bad, indent=1)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
