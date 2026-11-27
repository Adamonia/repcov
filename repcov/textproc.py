"""Word tokenizer and test corruption I3 (PROTOCOL sections 3 and 4)."""
from __future__ import annotations

import random
import re

WORD_RE = re.compile(r"\w+|[^\w\s]")
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def word_set(texts) -> set[str]:
    """All word tokens and all lowercase whitespace words of the texts."""
    out = set()
    for t in texts:
        out.update(word_tokenize(t))
        out.update(w.lower() for w in t.split())
    return out


def pseudo_word(rng: random.Random, forbidden: set) -> str:
    while True:
        n = rng.randint(5, 10)
        w = "".join(rng.choice(LETTERS) for _ in range(n))
        if w not in forbidden:
            return w


def corrupt_text(text: str, rho: float, seed: int, doc_id: str, forbidden: set) -> str:
    """Replace about rho of the whitespace words by new pseudo-words.

    The result is deterministic for (seed, doc_id).
    """
    if rho <= 0:
        return text
    words = text.split()
    if not words:
        return text
    rng = random.Random(f"repcov-I3|{seed}|{doc_id}")
    k = int(rho * len(words) + rng.random())  # unbiased rounding
    k = min(k, len(words))
    for i in rng.sample(range(len(words)), k):
        words[i] = pseudo_word(rng, forbidden)
    return " ".join(words)


def corrupt_docs(docs: list[dict], rho: float, seed: int, forbidden: set) -> list[dict]:
    if rho <= 0:
        return docs
    return [dict(d, text=corrupt_text(d["text"], rho, seed, d["id"], forbidden)) for d in docs]


# Settings of the sparse feature extractors (PROTOCOL section 3, S1 to S3).
SPARSE_PARAMS = {
    # TF-IDF vocabularies keep the 200000 most frequent features with df >= 2. This bounds the memory of
    # multinomial LR (lbfgs history = features x classes, up to 100 classes).
    "tfidf_word": dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200000),
    "tfidf_char": dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000),
    "counts_word": dict(analyzer="word", ngram_range=(1, 1), min_df=1),
}
