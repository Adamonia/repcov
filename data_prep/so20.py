"""Convert the StackOverflow-20 file (40000 posts, one tag each) to the uniform format.

Source: the research repo https://github.com/Adamonia/The-Impact-of-Alternative-Representations-of-Textual-Data-on-the-Quality-of-Classification-Models
The archive StackOverflowDataset.7z (data/raw/so20_repo) holds OneDrive_1_26.05.2025.zip, which holds
stack-overflow-data.csv (columns post, tags). The archive is read in place; nothing is extracted.
No official split: stratified 80/10/10, seed 42, then test is deduplicated against train.
"""
import io
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, SEED, build_dataset, stratified_indices  # noqa: E402

ZIP_PATH = os.path.join(RAW, "so20_check_7z", "OneDrive_1_26.05.2025.zip")
CSV_NAME = "stack-overflow-data.csv"
SOURCE_URL = "https://github.com/Adamonia/The-Impact-of-Alternative-Representations-of-Textual-Data-on-the-Quality-of-Classification-Models"


def pick(indices, labels, n):
    """Stratified sample of n positions from the given global indices (seed 42)."""
    sub = [labels[i] for i in indices]
    return [indices[j] for j in stratified_indices(sub, n, SEED)]


def build():
    with zipfile.ZipFile(ZIP_PATH) as z:
        raw = z.read(CSV_NAME)
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8")
    if list(df.columns) != ["post", "tags"]:
        raise ValueError(f"unexpected columns {list(df.columns)}")
    texts = list(df["post"])
    labels = list(df["tags"])
    n = len(texts)
    all_idx = list(range(n))
    n_train = round(0.8 * n)
    n_dev = round(0.1 * n)
    train_idx = sorted(pick(all_idx, labels, n_train))
    rest = sorted(set(all_idx) - set(train_idx))
    dev_idx = sorted(pick(rest, labels, n_dev))
    test_idx = sorted(set(rest) - set(dev_idx))

    def rows(idx):
        return [(str(i), texts[i], labels[i]) for i in idx]

    splits = {"train": rows(train_idx), "dev": rows(dev_idx), "test": rows(test_idx)}
    meta = dict(
        domain="software_engineering",
        task="topic classification (StackOverflow tags, one tag per post)",
        source_url=SOURCE_URL,
        license="CC BY-NC 4.0 (repo LICENSE)",
        citation=("Mastalerz A, Skowron T, Domanski A, Szygula J. The impact of diverse, alternative representations of "
                  "textual input data on the quality and computational demands of selected classification models in "
                  "datasets containing specialized vocabulary. Przeglad Elektrotechniczny 2025(8):158-168. "
                  "doi:10.15199/48.2025.08.21"),
        split_origin="created_seed42",
        dev_origin="created_seed42",
        notes=("No official split. Stratified 80/10/10 with seed 42 (largest remainder per tag), then test deduplicated "
               "against train. Text is the raw post with code markup kept; leading and trailing whitespace removed. "
               "Ids are row numbers in the CSV. Archive inside the repo: StackOverflowDataset.7z > "
               "OneDrive_1_26.05.2025.zip > stack-overflow-data.csv (the second CSV in that zip is byte-identical)."),
    )
    return build_dataset("so20", splits, meta)


if __name__ == "__main__":
    build()
