"""Convert the Medical Abstracts TC corpus (5 condition classes) to the uniform format.

Source: https://github.com/sebischair/Medical-Abstracts-TC-Corpus
Files: medical_tc_train.csv, medical_tc_test.csv (columns condition_label, medical_abstract),
medical_tc_labels.csv (condition_label, condition_name).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, fetch, build_dataset  # noqa: E402

BASE = "https://raw.githubusercontent.com/sebischair/Medical-Abstracts-TC-Corpus/main/"
REPO_DIR = os.path.join(RAW, "medabs")


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def build():
    labels_df = read_csv(fetch(BASE + "medical_tc_labels.csv", os.path.join(REPO_DIR, "medical_tc_labels.csv")))
    names = dict(zip(labels_df["condition_label"], labels_df["condition_name"]))
    splits = {}
    for s, fname in (("train", "medical_tc_train.csv"), ("test", "medical_tc_test.csv")):
        df = read_csv(fetch(BASE + fname, os.path.join(REPO_DIR, fname)))
        if list(df.columns) != ["condition_label", "medical_abstract"]:
            raise ValueError(f"{fname}: unexpected columns {list(df.columns)}")
        rows = []
        for i, (lab, text) in enumerate(zip(df["condition_label"], df["medical_abstract"])):
            if lab not in names:
                raise ValueError(f"{fname} row {i}: unknown label {lab!r}")
            rows.append((str(i), text, names[lab]))
        splits[s] = rows
    meta = dict(
        domain="medical (PubMed abstracts by condition)",
        task="topic classification",
        source_url=BASE + "medical_tc_train.csv, medical_tc_test.csv, medical_tc_labels.csv",
        license="Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0), per the LICENSE file in the repository",
        citation="Schopf, Braun and Matthes, Evaluating Unsupervised Text Classification: Zero-shot and Similarity-based Approaches (Medical Abstracts TC corpus)",
        split_origin="official",
        label_names=[names[k] for k in sorted(names, key=int)],
        notes=("Official train and test files, no official dev (dev carved from train). "
               "Label names come from medical_tc_labels.csv. Ids are row numbers in each CSV."),
    )
    return build_dataset("medical_abstracts", splits, meta)


if __name__ == "__main__":
    build()
