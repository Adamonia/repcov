"""Convert AG News (4 topic classes) to the uniform format.

Source: https://github.com/mhjabreel/CharCnn_Keras (data/ag_news_csv/{train,test}.csv, classes.txt).
CSV has no header: class index (1 to 4), title, description. Text = title + ". " + description.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, fetch, build_dataset  # noqa: E402

BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
REPO_DIR = os.path.join(RAW, "agnews")
LICENSE_NOTE = (
    "unclear, check: the repository has no LICENSE file (raw LICENSE URL returns 404) and the README "
    "names none; the data comes from the AG corpus used in Zhang, Zhao and LeCun 2015"
)


def build():
    classes_path = fetch(BASE + "classes.txt", os.path.join(REPO_DIR, "classes.txt"))
    with open(classes_path, encoding="utf-8") as f:
        classes = [c.strip() for c in f if c.strip()]
    if classes != ["World", "Sports", "Business", "Sci/Tech"]:
        raise ValueError(f"unexpected classes.txt: {classes}")
    splits = {}
    for s in ("train", "test"):
        path = fetch(BASE + f"{s}.csv", os.path.join(REPO_DIR, f"{s}.csv"))
        df = pd.read_csv(path, header=None, names=["cls", "title", "description"],
                         dtype=str, keep_default_na=False, encoding="utf-8")
        rows = []
        for i, (cls, title, desc) in enumerate(zip(df["cls"], df["title"], df["description"])):
            k = int(cls)
            if not 1 <= k <= 4:
                raise ValueError(f"{s} row {i}: bad class {cls!r}")
            rows.append((str(i), f"{title}. {desc}", classes[k - 1]))
        splits[s] = rows
    meta = dict(
        domain="general news",
        task="topic classification",
        source_url=BASE + "train.csv, test.csv, classes.txt",
        license=LICENSE_NOTE,
        citation="Zhang, Zhao and LeCun 2015, Character-level Convolutional Networks for Text Classification (NIPS)",
        split_origin="official",
        label_names=classes,
        notes=("Official train (120000) and test (7600) files. No official dev, so dev is carved from train. "
               "Text is title + '. ' + description as the protocol says. The raw CSV contains literal "
               "backslash sequences (for example a backslash followed by a letter) from the source; they are kept as they are. "
               "Ids are row numbers in each CSV."),
    )
    return build_dataset("ag_news", splits, meta)


if __name__ == "__main__":
    build()
