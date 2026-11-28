"""Coverage metrics measured before training (PROTOCOL section 5).

A metric function takes train counts and a test variant.
A test variant is a dict with the test unit counter and segmentation stats.
"""
from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections import Counter
from functools import lru_cache

import numpy as np

from .textproc import WORD_RE, SPARSE_PARAMS, word_tokenize
from .vocab import coverage_row, count_tokens

LANG_CODES = {"english": "en", "polish": "pl", "german": "de", "french": "fr", "spanish": "es"}
EMPTY = dict(oov_rate=None, under5_rate=None, under20_rate=None, type_oov_rate=None,
             random_mass=None, fertility=None, cont_word_rate=None, trunc_rate=None,
             jsd_train_test=None)


# ---- core numbers ----

def jsd(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence in bits (0 to 1) of two count distributions."""
    keys = list(set(p) | set(q))
    if not keys:
        return 0.0
    a = np.array([p.get(k, 0) for k in keys], dtype=float)
    b = np.array([q.get(k, 0) for k in keys], dtype=float)
    if a.sum() == 0 or b.sum() == 0:
        return 1.0
    a /= a.sum()
    b /= b.sum()
    m = 0.5 * (a + b)

    def kl(x):
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(x[nz] / m[nz])))

    return 0.5 * kl(a) + 0.5 * kl(b)


def coverage_from_counts(test_counter: Counter, train_counter: Counter, eff, is_random,
                         with_jsd: bool = True) -> dict:
    """oov, under5, under20, type_oov, random_mass and jsd.

    eff(u): effective train count of unit u (0 if the unit is unseen or mapped to UNK/ZERO).
    is_random(u): True if the row of u never gets a gradient and is not fixed.
    """
    units = list(test_counter)
    n = np.array([test_counter[u] for u in units], dtype=float)
    e = np.array([eff(u) for u in units], dtype=float)
    r = np.array([bool(is_random(u)) for u in units])
    total = n.sum()
    if total == 0:
        return {k: None for k in ("oov_rate", "under5_rate", "under20_rate", "type_oov_rate",
                                  "random_mass", "jsd_train_test")}
    return dict(
        oov_rate=float(n[e == 0].sum() / total),
        under5_rate=float(n[e < 5].sum() / total),
        under20_rate=float(n[e < 20].sum() / total),
        type_oov_rate=float(np.mean(e == 0)),
        random_mass=float(n[r].sum() / total),
        jsd_train_test=jsd(train_counter, test_counter) if with_jsd else None,
    )


def jsd_sparse(raw_vocab: dict, raw_counts, test_counter: Counter) -> float:
    """JSD (bits) between the raw train n-gram counts (vocab dict + count array) and the test counter."""
    p_total = float(raw_counts.sum())
    q_total = float(sum(test_counter.values()))
    if p_total == 0 or q_total == 0:
        return 1.0
    a_sum = b_sum = 0.0
    acc = 0.0
    for u, n in test_counter.items():
        i = raw_vocab.get(u)
        if i is None:
            continue
        a, b = raw_counts[i] / p_total, n / q_total
        m = 0.5 * (a + b)
        acc += 0.5 * a * np.log2(a / m) + 0.5 * b * np.log2(b / m)
        a_sum += a
        b_sum += b
    return float(acc + 0.5 * (1.0 - a_sum) + 0.5 * (1.0 - b_sum))


ALPHA_RE = re.compile(r"[^\W\d_]")


def alpha_words(text: str) -> list[str]:
    """Runs of word characters that contain at least one letter."""
    return [w for w in re.findall(r"\w+", text) if ALPHA_RE.search(w)]


def segmentation_stats(units_per_word, doc_lengths, max_len) -> dict:
    """fertility, cont_word_rate (alphabetic words only) and trunc_rate (docs longer than max_len)."""
    upw = np.asarray(units_per_word, dtype=float)
    dl = np.asarray(doc_lengths)
    return dict(
        fertility=float(upw.mean()) if len(upw) else None,
        cont_word_rate=float(np.mean(upw >= 2)) if len(upw) else None,
        trunc_rate=float(np.mean(dl > max_len)) if len(dl) else None,
    )


# ---- test variants per representation ----

def word_variant(texts, max_len: int = 256) -> dict:
    """Tokens are cut to max_len (what a neural model sees). trunc_rate counts the cut docs."""
    full = [word_tokenize(t) for t in texts]
    tokens = [t[:max_len] for t in full]
    per_word = [len(WORD_RE.findall(w.lower())) for t in texts for w in alpha_words(t)]
    return dict(tokens=tokens, counter=count_tokens(tokens),
                seg=segmentation_stats(per_word, [len(t) for t in full], max_len))


HASH_FEATURES = 2 ** 22


def hashed_counts(kind: str, texts, chunk: int = 500):
    """Occurrence counts and document frequencies of all n-grams of a sparse representation, per
    hash bucket (2^22 buckets). Memory stays bounded (two int64 arrays), also for char n-grams of
    long documents. Collisions are rare at this size and do not change the rates in a visible way."""
    from sklearn.feature_extraction.text import HashingVectorizer
    p = dict(SPARSE_PARAMS[kind])
    p.pop("min_df", None)
    p.pop("max_features", None)
    h = HashingVectorizer(**p, n_features=HASH_FEATURES, alternate_sign=False, norm=None)
    occ = np.zeros(HASH_FEATURES, dtype=np.int64)
    df = np.zeros(HASH_FEATURES, dtype=np.int64)
    texts = list(texts)
    for i in range(0, len(texts), chunk):
        x = h.transform(texts[i:i + chunk]).tocsr()
        x.sum_duplicates()
        np.add.at(occ, x.indices, np.rint(x.data).astype(np.int64))
        np.add.at(df, x.indices, 1)
    return occ, df


def sparse_train_hash(kind: str, train_texts, feature_names=None) -> dict:
    """Hashed train counts for the coverage of a sparse model, plus a mask of the buckets that are
    model features (feature_names of the fitted vectorizer; this applies min_df and max_features).
    If feature_names is None, the vectorizer is fitted here."""
    from sklearn.feature_extraction import FeatureHasher
    occ, df = hashed_counts(kind, train_texts)
    if feature_names is None:
        from sklearn.feature_extraction.text import CountVectorizer
        feature_names = CountVectorizer(**SPARSE_PARAMS[kind]).fit(list(train_texts)).get_feature_names_out()
    fh = FeatureHasher(n_features=HASH_FEATURES, input_type="string", alternate_sign=False)
    kept = np.zeros(HASH_FEATURES, dtype=bool)
    names = list(feature_names)
    if names:
        kept[fh.transform([[f] for f in names]).indices] = True
    return dict(occ=occ, df=df, kept=kept)


def sparse_variant(kind: str, texts) -> dict:
    occ, _ = hashed_counts(kind, texts)
    return dict(occ=occ, seg=dict(fertility=None, cont_word_rate=None, trunc_rate=None))


def units_per_alpha_word(text: str, offsets) -> list[int]:
    """Units per alphabetic word (a run of word characters with a letter), from token offsets."""
    spans = [m.span() for m in re.finditer(r"\w+", text) if ALPHA_RE.search(m.group())]
    starts = [a for a, _ in spans]
    counts = [0] * len(spans)
    for a, b in offsets:
        if b <= a or text[a:b].isspace():
            continue
        j = bisect_right(starts, b - 1) - 1
        if j >= 0 and b - 1 < spans[j][1]:
            counts[j] += 1
    return counts


def subword_variant(encode_fn, texts, max_len: int = 256) -> dict:
    """encode_fn(texts) -> list of (ids, offsets). Used for BPE and HF tokenizers."""
    enc = encode_fn(texts)
    c = Counter()
    per_word = []
    lens = []
    for t, (ids, offs) in zip(texts, enc):
        c.update(ids[:max_len])  # units the model sees
        lens.append(len(ids))
        per_word.extend(units_per_alpha_word(t, offs))
    return dict(counter=c, seg=segmentation_stats(per_word, lens, max_len))


def bpe_encode_fn(tok):
    def fn(texts):
        return [(e.ids, e.offsets) for e in tok.encode_batch(list(texts))]
    return fn


def hf_encode_fn(tok):
    def fn(texts):
        out = tok(list(texts), add_special_tokens=False, return_offsets_mapping=True,
                  truncation=False)
        return list(zip(out["input_ids"], out["offset_mapping"]))
    return fn


# ---- metrics for one (representation, handling, test variant) ----

def word_coverage(vocab, train_counter: Counter, variant: dict) -> dict:
    stoi = vocab.stoi
    rand = vocab.row_random()
    eff = lambda w: train_counter.get(w, 0) if w in stoi else 0
    is_random = lambda w: rand[coverage_row(vocab, w)]
    out = coverage_from_counts(variant["counter"], train_counter, eff, is_random)
    return {**EMPTY, **out, **variant["seg"]}


def sparse_coverage(train_hash: dict, variant: dict) -> dict:
    """Coverage of a sparse model from hashed counts. A test n-gram is covered when it is a model
    feature (in the fitted vocabulary: df >= min_df and within max_features); its effective count is
    its train count.
    JSD compares the raw train and test n-gram distributions (all n-grams, before min_df)."""
    t = variant["occ"]
    total = float(t.sum())
    if total == 0:
        return {**EMPTY, **variant["seg"]}
    occ, df = train_hash["occ"], train_hash["df"]
    eff = np.where(train_hash["kept"], occ, 0)
    nz = t > 0
    tn, en = t[nz], eff[nz]
    p = occ / max(float(occ.sum()), 1.0)
    q = t / total
    m = 0.5 * (p + q)

    def kl(x):
        k = x > 0
        return float(np.sum(x[k] * np.log2(x[k] / m[k])))

    out = dict(oov_rate=float(tn[en == 0].sum() / total),
               under5_rate=float(tn[en < 5].sum() / total),
               under20_rate=float(tn[en < 20].sum() / total),
               type_oov_rate=float(np.mean(en == 0)),
               random_mass=0.0,
               jsd_train_test=0.5 * kl(p) + 0.5 * kl(q))
    return {**EMPTY, **out, **variant["seg"]}


def unit_coverage(train_counter: Counter, variant: dict, scratch: bool) -> dict:
    """BPE (scratch=True: unseen units are random rows) and HF tokenizers (scratch=False)."""
    eff = lambda u: train_counter.get(u, 0)
    is_random = (lambda u: train_counter.get(u, 0) == 0) if scratch else (lambda u: False)
    out = coverage_from_counts(variant["counter"], train_counter, eff, is_random)
    return {**EMPTY, **out, **variant["seg"]}


# ---- dataset level ----

@lru_cache(maxsize=8)
def common_words(lang: str, n: int = 50000) -> frozenset:
    import wordfreq
    return frozenset(wordfreq.top_n_list(lang, n))


def lang_code(language) -> str | None:
    s = str(language or "en").lower()
    if s in LANG_CODES:
        return LANG_CODES[s]
    return s if len(s) == 2 else None


def domain_specificity(test_tokens, language) -> float | None:
    """Share of alphabetic test word tokens not in the 50 000 most common words."""
    code = lang_code(language)
    if code is None:
        return None
    try:
        common = common_words(code)
    except Exception:
        return None
    n = m = 0
    for toks in test_tokens:
        for t in toks:
            if t.isalpha():
                n += 1
                m += t not in common
    return m / n if n else None


def zipf_alpha(train_counter: Counter) -> float | None:
    """Negative slope of the log-frequency vs log-rank line (train words)."""
    freqs = np.array(sorted(train_counter.values(), reverse=True), dtype=float)
    if len(freqs) < 3:
        return None
    ranks = np.arange(1, len(freqs) + 1, dtype=float)
    slope = np.polyfit(np.log(ranks), np.log(freqs), 1)[0]
    return float(-slope)


# ---- command line ----

def main(argv=None):
    from .data import load_dataset, stratified_indices
    from .textproc import corrupt_docs, word_set
    from .vocab import build_vocab

    ap = argparse.ArgumentParser(description="Print coverage metrics as JSON.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rep", default="word",
                    choices=["word", "tfidf_word", "tfidf_char", "counts_word", "bpe", "hf"])
    ap.add_argument("--handling", default="random_rows")
    ap.add_argument("--vocab-cap", type=int, default=None)
    ap.add_argument("--bpe-vocab", type=int, default=8000)
    ap.add_argument("--hf-model", default="bert-base-uncased")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corruption", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--root", default=None)
    a = ap.parse_args(argv)

    ds = load_dataset(a.dataset, a.root)
    idx = stratified_indices([d["label"] for d in ds["train"]], a.train_frac, a.seed)
    train = [ds["train"][i] for i in idx]
    forbidden = word_set(d["text"] for s in ("train", "dev", "test") for d in ds[s])
    test = corrupt_docs(ds["test"], a.corruption, a.seed, forbidden)
    tr_texts = [d["text"] for d in train]
    te_texts = [d["text"] for d in test]

    if a.rep == "word":
        tr_tok = [word_tokenize(t)[:a.max_len] for t in tr_texts]
        dev_tok = [word_tokenize(d["text"])[:a.max_len] for d in ds["dev"]]
        te_tok = [word_tokenize(d["text"])[:a.max_len] for d in ds["test"]]  # uncorrupted, for random_rows
        vocab = build_vocab(a.handling, tr_tok, dev_tok, te_tok, a.vocab_cap)
        var = word_variant(te_texts, a.max_len)
        if a.handling == "random_rows" and not vocab.capped:
            from .vocab import extend_vocab
            vocab = extend_vocab(vocab, var["tokens"])
        out = word_coverage(vocab, count_tokens(tr_tok), var)
    elif a.rep in SPARSE_PARAMS:
        out = sparse_coverage(sparse_train_hash(a.rep, tr_texts), sparse_variant(a.rep, te_texts))
    elif a.rep == "bpe":
        from .models import train_bpe
        tok = train_bpe(tr_texts, a.bpe_vocab)
        fn = bpe_encode_fn(tok)
        tr_c = subword_variant(fn, tr_texts, a.max_len)["counter"]
        out = unit_coverage(tr_c, subword_variant(fn, te_texts, a.max_len), scratch=True)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.hf_model, use_fast=True)
        fn = hf_encode_fn(tok)
        tr_c = subword_variant(fn, tr_texts, a.max_len)["counter"]
        out = unit_coverage(tr_c, subword_variant(fn, te_texts, a.max_len), scratch=False)

    tr_words = count_tokens(word_tokenize(t)[:a.max_len] for t in tr_texts)
    out["domain_specificity"] = domain_specificity([word_tokenize(d["text"]) for d in ds["test"]],
                                                   ds["meta"].get("language"))
    out["zipf_alpha"] = zipf_alpha(tr_words)
    out.update(dataset=a.dataset, rep=a.rep, handling=a.handling, corruption=a.corruption,
               train_frac=a.train_frac, seed=a.seed)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
