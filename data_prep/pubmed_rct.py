"""Convert PubMed 20k RCT (sentence role classification) to the uniform format.

Source: https://github.com/Franck-Dernoncourt/pubmed-rct (PubMed_20k_RCT/{train,dev,test}.txt).
Lines starting with "###" hold abstract ids. Other non-empty lines are "LABEL<TAB>sentence".
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, fetch, build_dataset  # noqa: E402

BASE = "https://raw.githubusercontent.com/Franck-Dernoncourt/pubmed-rct/master/PubMed_20k_RCT/"
REPO_DIR = os.path.join(RAW, "pubmed")
LICENSE_NOTE = (
    "unclear, check: the repository has no LICENSE file (raw LICENSE URL returns 404). "
    "The README says the PubMed source may carry copyright and that NLM gives no legal advice"
)


def parse(path):
    """Yield (id, text, label) with id = abstract_id_lineno (1-based line within the abstract)."""
    rows = []
    abstract_id = None
    lineno = 0
    with open(path, encoding="utf-8", newline="") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith("###"):
                abstract_id = line[3:].strip()
                lineno = 0
                continue
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}: expected LABEL<TAB>sentence, got {len(parts)} fields")
            if abstract_id is None:
                raise ValueError(f"{path}: sentence before first ### id")
            lineno += 1
            label, sentence = parts
            rows.append((f"{abstract_id}_{lineno}", sentence, label))
    return rows


def build():
    splits = {}
    for s in ("train", "dev", "test"):
        path = fetch(BASE + f"{s}.txt", os.path.join(REPO_DIR, f"{s}.txt"))
        splits[s] = parse(path)
    meta = dict(
        domain="biomedical (PubMed abstracts of randomised controlled trials)",
        task="sentence role classification (sequential sentence classification)",
        source_url=BASE + "{train,dev,test}.txt",
        license=LICENSE_NOTE,
        citation="Dernoncourt and Lee 2017, PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical Abstracts (IJCNLP); this file is the 20k subset",
        split_origin="official",
        dev_origin="official",
        notes=("Official train, dev and test files. Each text is one sentence; the sentence context of the abstract is not used. "
               "Labels: BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS. "
               "Ids are abstract_id_lineno. The text is not numbers-replaced (no @ signs)."),
    )
    return build_dataset("pubmed20k_rct", splits, meta)


if __name__ == "__main__":
    build()
