"""Convert the five text_gcn corpora (20ng, R8, R52, ohsumed, mr) to the uniform format.

Source: https://github.com/yao8839836/text_gcn (raw files under data/corpus/<NAME>.txt
and the index data/<NAME>.txt with doc_name, split and label per line).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, fetch, build_dataset  # noqa: E402

BASE = "https://raw.githubusercontent.com/yao8839836/text_gcn/master/"
REPO_DIR = os.path.join(RAW, "tgcn")
LICENSE_NOTE = (
    "unclear, check: the text_gcn repository has no LICENSE file "
    "(raw LICENSE URL returns 404) and the README names none"
)
TEST_NAMES = {"test", "20news-bydate-test"}
TRAIN_NAMES = {"train", "training", "20news-bydate-train"}

SPECS = {
    "20ng": dict(
        src="20ng", domain="general (Usenet newsgroup posts)", task="topic classification",
        citation="Lang 1995, NewsWeeder: Learning to Filter Netnews (ICML); packaged by Yao, Mao and Luo 2019 (text_gcn, AAAI)",
        notes="Official 20news-bydate split (train/test) from text_gcn index. Labels are newsgroup names.",
    ),
    "r8": dict(
        src="R8", domain="financial news (Reuters-21578)", task="topic classification",
        citation="Reuters-21578 collection; split and labels packaged by Yao, Mao and Luo 2019 (text_gcn, AAAI)",
        notes="Reuters-21578, 8 classes, official split from text_gcn index.",
    ),
    "r52": dict(
        src="R52", domain="financial news (Reuters-21578)", task="topic classification",
        citation="Reuters-21578 collection; split and labels packaged by Yao, Mao and Luo 2019 (text_gcn, AAAI)",
        notes="Reuters-21578, 52 classes, official split from text_gcn index. Some classes have very few documents.",
    ),
    "ohsumed": dict(
        src="ohsumed", domain="medical abstracts (MeSH disease categories)", task="topic classification",
        citation="Hersh et al. 1994, OHSUMED: an interactive retrieval evaluation and new large test collection (SIGIR); single-label subset packaged by Yao, Mao and Luo 2019 (text_gcn, AAAI)",
        notes="Single-label OHSUMED subset (23 MeSH disease categories C01 to C23), official split from text_gcn index. Index uses 'training' for the train split. Labels are category codes, not names.",
    ),
    "mr": dict(
        src="mr", domain="general (movie reviews)", task="sentiment classification",
        citation="Pang and Lee 2005, Seeing stars: exploiting class relationships for sentiment categorization with respect to rating scales (ACL)",
        notes="Movie review sentences (MR). Labels are 0 and 1. The repo does not name them; the usual reading is 0 = negative, 1 = positive (check).",
        label_names=["0", "1"],
    ),
}


def read_side(path):
    # newline="" keeps bare carriage returns inside documents; they are not record separators.
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        text = f.read()
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.replace("\r", " ") for line in lines]


def load(spec):
    src = spec["src"]
    corpus = fetch(BASE + f"data/corpus/{src}.txt", os.path.join(REPO_DIR, "data", "corpus", f"{src}.txt"))
    index = fetch(BASE + f"data/{src}.txt", os.path.join(REPO_DIR, "data", f"{src}.txt"))
    docs = read_side(corpus)
    rows = read_side(index)
    if len(docs) != len(rows):
        raise ValueError(f"{src}: {len(docs)} documents but {len(rows)} index rows")
    splits = {"train": [], "test": []}
    for i, (doc, row) in enumerate(zip(docs, rows)):
        parts = row.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{src}: index row {i} has {len(parts)} fields")
        _doc_name, split_name, label = parts
        if split_name in TEST_NAMES:
            split = "test"
        elif split_name in TRAIN_NAMES:
            split = "train"
        else:
            raise ValueError(f"{src}: unknown split value {split_name!r}")
        splits[split].append((str(i), doc, label))
    return splits


def build(name):
    spec = SPECS[name]
    splits = load(spec)
    meta = dict(
        domain=spec["domain"], task=spec["task"],
        source_url=BASE + f"data/corpus/{spec['src']}.txt (documents) and " + BASE + f"data/{spec['src']}.txt (index)",
        license=LICENSE_NOTE, citation=spec["citation"], notes=spec["notes"],
        split_origin="official", label_names=spec.get("label_names"),
    )
    return build_dataset(name, splits, meta)


def build_all():
    return [build(n) for n in SPECS]


if __name__ == "__main__":
    build_all()
