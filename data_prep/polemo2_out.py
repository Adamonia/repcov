"""Out-of-domain test set of KLEJ PolEmo 2.0-OUT, for the natural shift test (PROTOCOL item 12).

PolEmo 2.0-OUT has the training set of PolEmo 2.0-IN (medicine and hotel reviews) and a test set of
product and school reviews. The models trained on polemo2_in are scored on this test set without any
training. The folder data/processed/polemo2_out gets:
  - test.jsonl: the out-of-domain test set (texts that also occur in the polemo2_in train or dev split
    are dropped, as in common.build_dataset);
  - train.jsonl, dev.jsonl: copies of the polemo2_in splits (the loaders need all three splits);
  - meta.json, with the share of the PolEmo 2.0-OUT training texts that are in the polemo2_in training split.

Run from the project root (needs the polemo2_in folder and internet access to Hugging Face):
    python data_prep\\polemo2_out.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common  # noqa: E402

HF_ID = "allegro/klej-polemo2-out"
SOURCE = "polemo2_in"
NAME = "polemo2_out"


def rows_of(split):
    out = []
    for i, r in enumerate(split):
        text = (r.get("sentence") or "").strip()
        if text:
            out.append({"id": f"out-test-{i}", "text": text, "label": str(r["target"])})
    return out


def main():
    from datasets import load_dataset
    processed = os.path.join(ROOT, "data", "processed")
    src = os.path.join(processed, SOURCE)
    train = common.read_jsonl(os.path.join(src, "train.jsonl"))
    dev = common.read_jsonl(os.path.join(src, "dev.jsonl"))
    with open(os.path.join(src, "meta.json"), encoding="utf-8") as f:
        src_meta = json.load(f)

    ds = load_dataset(HF_ID)
    raw_test = rows_of(ds["test"])
    known = {r["text"] for r in train} | {r["text"] for r in dev}
    test = [r for r in raw_test if r["text"] not in known]
    labels = set(src_meta["label_names"])
    unknown = {r["label"] for r in test} - labels
    if unknown:
        raise SystemExit(f"labels not in {SOURCE}: {sorted(unknown)}")
    train_texts = {r["text"] for r in train}
    out_train = [(r.get("sentence") or "").strip() for r in ds["train"]]
    same = sum(t in train_texts for t in out_train) / max(len(out_train), 1)
    if same < 0.99:
        print(f"WARNING: only {same:.1%} of the {HF_ID} training texts are in the {SOURCE} training split")

    folder = os.path.join(processed, NAME)
    os.makedirs(folder, exist_ok=True)
    common.write_jsonl(os.path.join(folder, "train.jsonl"), train)
    common.write_jsonl(os.path.join(folder, "dev.jsonl"), dev)
    common.write_jsonl(os.path.join(folder, "test.jsonl"), test)
    meta = {
        "name": NAME,
        "domain": "consumer_reviews_pl_out_of_domain (products, school)",
        "language": "pl",
        "task": "single-label text classification",
        "n_classes": len(labels),
        "label_names": src_meta["label_names"],
        "source_url": f"https://huggingface.co/datasets/{HF_ID}",
        "license": src_meta.get("license"),
        "citation": src_meta.get("citation"),
        "split_origin": "official test split; train and dev copied from " + SOURCE,
        "n_train": len(train),
        "n_dev": len(dev),
        "n_test": len(test),
        "counts": {"test_raw": len(ds["test"]), "test_nonempty": len(raw_test),
                   "test_dup_dropped": len(raw_test) - len(test)},
        "out_train_in_source_train": round(same, 4),
        "notes": "Natural shift test (PROTOCOL item 12): the polemo2_in models are scored on this test set.",
    }
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"{NAME}: test={len(test)} (dropped {len(raw_test) - len(test)} duplicates), "
          f"training texts shared with {SOURCE}: {same:.1%}")


if __name__ == "__main__":
    main()
