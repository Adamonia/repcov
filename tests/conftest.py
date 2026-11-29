import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLASSES = ["A", "B", "C"]


def make_docs(prefix, n, rng):
    docs = []
    for i in range(n):
        k = i % 3
        words = [f"c{k}w{rng.randint(0, 7)}" for _ in range(6)]
        words += [f"common{rng.randint(0, 11)}" for _ in range(6)]
        words.append("the")
        words.append(f"{prefix}{i}")  # a word that occurs once in the whole data
        rng.shuffle(words)
        docs.append({"id": f"{prefix}-{i}", "text": " ".join(words) + ".", "label": CLASSES[k]})
    return docs


def write_dataset(root: Path, name="toy", n=(90, 30, 45)):
    rng = random.Random(1)
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    for split, prefix, size in zip(("train", "dev", "test"), ("tr", "dv", "te"), n):
        with open(folder / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for d in make_docs(prefix, size, rng):
                f.write(json.dumps(d) + "\n")
    meta = dict(name=name, domain="synthetic", language="en", task="toy", n_classes=3,
                label_names=CLASSES, n_train=n[0], n_dev=n[1], n_test=n[2])
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("processed")
    write_dataset(root)
    return root
