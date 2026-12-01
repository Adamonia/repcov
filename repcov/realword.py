"""Real-word test corruption (I3R): the control for the pseudo-word corruption I3.

I3 replaces test words with random letter strings. A reviewer can ask if the loss comes from the
coverage of the representation or only from strings that are not words. I3R replaces the same share of
test words with real words. The words come from the training texts of datasets in OTHER domains of the
same language, so they are specialist words that the target dataset never contains. Example: a news test
text gets words such as "angioplasty" or "indemnification".

Rules for the lexicon of a target dataset:
  - donors: all other datasets with the same language and a different domain group (DOMAIN_GROUP);
  - a word: letters only, 4 to 20 characters, at least MIN_DONOR_COUNT occurrences in the training split
    of one donor, and at least half of them in lowercase (this removes names);
  - the word is a word of the language, but not a common one: its Zipf frequency in the wordfreq list is
    from ZIPF_MIN to ZIPF_MAX. This removes code identifiers and typing errors, and keeps specialist words;
  - the word occurs in no split of the target dataset (same test as the pseudo-words of I3).
The source-code dataset (devign_defect) takes English donors.
The lexicon is sorted, so it does not depend on the order of the files. Each word keeps its donor domain.

The selection of the positions is the same as in I3: about rho of the whitespace words, deterministic for
(seed, doc id). Thus I3 and I3R change the same positions of a document.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from .data import data_root, dataset_available, read_jsonl
from .textproc import word_set

# Domain groups of the 22 datasets (Table 2 of the article).
DOMAIN_GROUP = {
    "20ng": "news", "r8": "news", "r52": "news", "ag_news": "news",
    "mr": "reviews", "polemo2_in": "reviews",
    "ohsumed": "medicine", "pubmed20k_rct": "medicine", "medical_abstracts": "medicine",
    "health_fact": "medicine", "drug_reviews": "medicine",
    "lex_ledgar": "law", "lex_scotus": "law", "abusive_clauses_pl": "law",
    "fin_tweets_sentiment": "finance", "fin_tweets_topic": "finance",
    "arxiv_abstracts_single": "science", "patent_abstracts": "patents",
    "so20": "software", "so_quality": "software", "cve_cwe": "software", "devign_defect": "software",
}
MIN_DONOR_COUNT = 5
MIN_LEN, MAX_LEN = 4, 20
ZIPF_MIN, ZIPF_MAX = 1.0, 4.0
LOWER_SHARE = 0.5  # share of lowercase occurrences in the donor; removes names
LETTER_RUN = re.compile(r"[^\W\d_]+")
SPLITS = ("train", "dev", "test")


def _language(name: str, root=None) -> str:
    with open(data_root(root) / name / "meta.json", encoding="utf-8") as f:
        lang = json.load(f).get("language", "en")
    return lang if lang in ("en", "pl") else "en"  # source code: English donors


def donors_for(target: str, root=None) -> list[str]:
    """Datasets with the same language and another domain group. Sorted."""
    lang, group = _language(target, root), DOMAIN_GROUP[target]
    return sorted(d for d in DOMAIN_GROUP
                  if d != target and DOMAIN_GROUP[d] != group and dataset_available(d, root)
                  and _language(d, root) == lang)


def _ok(w: str) -> bool:
    return w.isalpha() and MIN_LEN <= len(w) <= MAX_LEN


def build_lexicon(target: str, root=None) -> dict:
    """{"target", "language", "donors", "words": [[word, donor_domain, zipf], ...]} for one target dataset."""
    folder = data_root(root)
    forbidden = set()
    for s in SPLITS:
        forbidden |= word_set(d["text"] for d in read_jsonl(folder / target / f"{s}.jsonl"))
    best = {}  # word -> (count, donor domain): the donor where the word is most frequent
    donors = donors_for(target, root)
    for donor in donors:
        cnt, low = Counter(), Counter()
        for d in read_jsonl(folder / donor / "train.jsonl"):
            for raw in LETTER_RUN.findall(d["text"]):
                w = raw.lower()
                if _ok(w):
                    cnt[w] += 1
                    low[w] += raw == w
        for w, c in cnt.items():
            if (c >= MIN_DONOR_COUNT and low[w] >= LOWER_SHARE * c and w not in forbidden
                    and c > best.get(w, (0, ""))[0]):
                best[w] = (c, DOMAIN_GROUP[donor])
    import wordfreq
    lang = _language(target, root)
    words = []
    for w, (c, dom) in sorted(best.items()):
        z = wordfreq.zipf_frequency(w, lang)
        if ZIPF_MIN <= z <= ZIPF_MAX:
            words.append([w, dom, z])
    return dict(target=target, language=lang, donors=donors, min_donor_count=MIN_DONOR_COUNT,
                zipf_range=[ZIPF_MIN, ZIPF_MAX], words=words)


def lexicon(target: str, root=None, cache_dir=None) -> dict:
    """Build the lexicon once and keep it as data/realword/<target>.json (part of the protocol)."""
    cache = Path(cache_dir) if cache_dir else data_root(root).parent / "realword"
    path = cache / f"{target}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    lex = build_lexicon(target, root)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    return lex


def corrupt_text_real(text: str, rho: float, seed: int, doc_id: str, words: list[str]) -> str:
    """Replace about rho of the whitespace words by real out-of-domain words.

    The positions are the positions of I3 (same random stream, same draws), so only the new words differ.
    """
    if rho <= 0 or not words:
        return text
    toks = text.split()
    if not toks:
        return text
    rng = random.Random(f"repcov-I3|{seed}|{doc_id}")
    k = min(int(rho * len(toks) + rng.random()), len(toks))
    pos = rng.sample(range(len(toks)), k)
    pick = random.Random(f"repcov-I3R|{seed}|{doc_id}")
    for i in pos:
        toks[i] = pick.choice(words)
    return " ".join(toks)


def corrupt_docs_real(docs: list[dict], rho: float, seed: int, words: list[str]) -> list[dict]:
    if rho <= 0:
        return docs
    return [dict(d, text=corrupt_text_real(d["text"], rho, seed, d["id"], words)) for d in docs]
