"""Word vocabularies and the five unseen-token handlings (PROTOCOL section 3).

Row 0 is PAD. Row 1 is the special row (UNK or ZERO). Words start at row 2.
Only random_rows reads dev and test text. All other handlings read train only.
"""
from __future__ import annotations

import zlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

PAD = 0
SPECIAL = 1
HANDLINGS = ("random_rows", "unk_untrained", "unk_trained", "zero", "subword_compose")
N_BUCKETS = 2 ** 18
NGRAM_MIN, NGRAM_MAX = 3, 6
MAX_WORD_CHARS = 40


@dataclass
class Vocab:
    handling: str
    stoi: dict                      # word -> row id
    n_rows: int
    trained: np.ndarray             # bool per row: row appears in train data
    frozen_rows: tuple = ()         # rows fixed at zero
    capped: bool = False
    types: dict = field(default_factory=dict)  # subword_compose: word -> type id (0 is PAD)
    bucket_cache: dict = field(default_factory=dict)

    @property
    def special_id(self) -> int:
        return SPECIAL

    def row_random(self) -> np.ndarray:
        """Bool per row: row never gets a gradient and is not fixed."""
        r = ~self.trained
        r[PAD] = False
        for f in self.frozen_rows:
            r[f] = False
        return r


def count_tokens(token_lists) -> Counter:
    c = Counter()
    for t in token_lists:
        c.update(t)
    return c


def build_vocab(handling: str, train_tokens, dev_tokens=None, test_tokens=None,
                vocab_cap: int | None = None, min_count_unk_trained: int = 2) -> Vocab:
    """Build the vocabulary for one handling.

    train_tokens, dev_tokens, test_tokens: lists of token lists.
    dev and test tokens are used only by random_rows (text only, no labels).
    vocab_cap: keep the V most frequent train words. Other words use the special row.
    """
    if handling not in HANDLINGS:
        raise ValueError(f"unknown handling: {handling}")
    if handling == "random_rows" and vocab_cap is not None:
        raise ValueError("random_rows with a vocabulary cap is not defined (it would not be random_rows)")
    train_c = count_tokens(train_tokens)
    if handling == "random_rows":
        all_c = Counter(train_c)
        all_c.update(count_tokens(dev_tokens or []))
        all_c.update(count_tokens(test_tokens or []))
        words = sorted(all_c, key=lambda w: (-train_c.get(w, 0), -all_c[w], w))
    elif handling == "unk_trained":
        words = sorted((w for w, n in train_c.items() if n >= min_count_unk_trained),
                       key=lambda w: (-train_c[w], w))
    else:
        words = sorted(train_c, key=lambda w: (-train_c[w], w))
    capped = vocab_cap is not None and len(words) > vocab_cap
    if vocab_cap is not None:
        words = words[:vocab_cap]
    stoi = {w: i + 2 for i, w in enumerate(words)}
    n_rows = len(words) + 2
    trained = np.zeros(n_rows, dtype=bool)
    mapped_to_special = 0
    for w, n in train_c.items():
        row = stoi.get(w)
        if row is None:
            mapped_to_special += n
        else:
            trained[row] = True
    if handling == "subword_compose":
        mapped_to_special = 0  # unseen words are composed, not mapped to a row
    trained[SPECIAL] = mapped_to_special > 0
    frozen = (SPECIAL,) if handling == "zero" else ()
    return Vocab(handling=handling, stoi=stoi, n_rows=n_rows, trained=trained,
                 frozen_rows=frozen, capped=capped)


def coverage_row(vocab: Vocab, word: str) -> int:
    """Row used to judge a word in coverage metrics."""
    if vocab.handling == "subword_compose":
        return vocab.stoi.get(word, PAD)
    return vocab.stoi.get(word, SPECIAL)


def extend_vocab(vocab: Vocab, token_lists) -> Vocab:
    """Return a vocabulary that also knows the words of a corrupted test set.

    random_rows (no cap): new words get new untrained rows (the tokenizer sees all text).
    subword_compose: new words get new type ids (hash only, no learning).
    Other handlings: unchanged.
    """
    h = vocab.handling
    if h == "random_rows" and not vocab.capped:
        new = sorted({w for t in token_lists for w in t} - vocab.stoi.keys())
        if not new:
            return vocab
        stoi = dict(vocab.stoi)
        for i, w in enumerate(new):
            stoi[w] = vocab.n_rows + i
        trained = np.concatenate([vocab.trained, np.zeros(len(new), dtype=bool)])
        return Vocab(handling=h, stoi=stoi, n_rows=vocab.n_rows + len(new), trained=trained,
                     frozen_rows=vocab.frozen_rows, capped=vocab.capped)
    return vocab


# ---- hashed character n-grams (subword_compose) ----

def word_buckets(vocab: Vocab, word: str) -> np.ndarray:
    """Bucket ids of the char 3-6 grams of '<word>'. Stable hash (crc32)."""
    got = vocab.bucket_cache.get(word)
    if got is not None:
        return got
    w = "<" + word[:MAX_WORD_CHARS] + ">"
    grams = {w[i:i + n] for n in range(NGRAM_MIN, NGRAM_MAX + 1) for i in range(len(w) - n + 1)}
    ids = np.array(sorted(zlib.crc32(g.encode("utf-8")) % N_BUCKETS for g in grams), dtype=np.int64)
    vocab.bucket_cache[word] = ids
    return ids


def encode(vocab: Vocab, tokens: list[str], max_len: int | None = None) -> list[int]:
    """Token list to ids. subword_compose returns type ids (registered on demand)."""
    if max_len is not None:
        tokens = tokens[:max_len]
    if vocab.handling == "subword_compose":
        types = vocab.types
        out = []
        for w in tokens:
            t = types.get(w)
            if t is None:
                t = len(types) + 1
                types[w] = t
            out.append(t)
        return out
    get = vocab.stoi.get
    return [get(w, SPECIAL) for w in tokens]


def encode_all(vocab: Vocab, token_lists, max_len: int | None = None) -> list[list[int]]:
    return [encode(vocab, t, max_len) for t in token_lists]


def type_tables(vocab: Vocab):
    """Flat bucket ids, offsets and type -> train row, for subword_compose.

    Type 0 is PAD with an empty bag.
    """
    n = len(vocab.types) + 1
    words = [""] * n
    for w, t in vocab.types.items():
        words[t] = w
    bags = [np.zeros(0, dtype=np.int64)] + [word_buckets(vocab, w) for w in words[1:]]
    lens = np.array([len(b) for b in bags], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    flat = np.concatenate(bags) if n > 1 else np.zeros(0, dtype=np.int64)
    type_row = np.array([0] + [vocab.stoi.get(w, PAD) for w in words[1:]], dtype=np.int64)
    return flat, offsets, type_row
