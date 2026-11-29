import numpy as np
import pytest
import torch

from repcov import coverage as cov
from repcov.data import load_dataset, label_index, stratified_indices, filter_available, dataset_available
from repcov.models import build_scratch
from repcov.textproc import corrupt_text, corrupt_docs, word_tokenize, word_set
from repcov.train import fit_scratch
from repcov.vocab import build_vocab, count_tokens, encode_all, extend_vocab, HANDLINGS


def toks(texts):
    return [word_tokenize(t) for t in texts]


def test_tokenizer_and_data(toy_root):
    assert word_tokenize("Hello, World-1!") == ["hello", ",", "world", "-", "1", "!"]
    ds = load_dataset("toy", toy_root)
    assert len(ds["train"]) == 90 and label_index(ds) == {"A": 0, "B": 1, "C": 2}
    idx = stratified_indices([d["label"] for d in ds["train"]], 0.1, 0)
    assert len(idx) == 9
    assert sorted(set(ds["train"][i]["label"] for i in idx)) == ["A", "B", "C"]
    assert list(idx) == list(stratified_indices([d["label"] for d in ds["train"]], 0.1, 0))
    assert not dataset_available("nope", toy_root)
    with pytest.warns(UserWarning):
        assert filter_available(["toy", "nope"], toy_root) == ["toy"]


def test_corruption(toy_root):
    ds = load_dataset("toy", toy_root)
    forbidden = word_set(d["text"] for s in ("train", "dev", "test") for d in ds[s])
    a = corrupt_docs(ds["test"], 0.2, 0, forbidden)
    b = corrupt_docs(ds["test"], 0.2, 0, forbidden)
    c = corrupt_docs(ds["test"], 0.2, 1, forbidden)
    assert a == b and a != c
    changed = tot = 0
    for old, new in zip(ds["test"], a):
        ow, nw = old["text"].split(), new["text"].split()
        assert len(ow) == len(nw)
        for x, y in zip(ow, nw):
            tot += 1
            if x != y:
                changed += 1
                assert 5 <= len(y) <= 10 and y.isalpha() and y.lower() not in forbidden
    assert 0.12 < changed / tot < 0.28
    assert corrupt_text("a b c", 0.0, 0, "x", forbidden) == "a b c"


def test_no_test_text_in_vocab(toy_root):
    ds = load_dataset("toy", toy_root)
    tr, dv, te = (toks([d["text"] for d in ds[s]]) for s in ("train", "dev", "test"))
    train_words = set(w for t in tr for w in t)
    other_words = set(w for t in dv + te for w in t) - train_words
    assert other_words
    for h in HANDLINGS:
        v = build_vocab(h, tr, dv, te)
        known = set(v.stoi)
        if h == "random_rows":
            assert other_words <= known
        else:
            assert known <= train_words, h
            assert not (known & other_words), h
    v = build_vocab("unk_trained", tr, dv, te)
    counts = count_tokens(tr)
    assert all(counts[w] >= 2 for w in v.stoi)
    v = build_vocab("zero", tr, dv, te, vocab_cap=5)
    assert len(v.stoi) == 5 and v.capped


@pytest.mark.parametrize("handling,model", [("random_rows", "pool"), ("unk_untrained", "pool"),
                                            ("zero", "pool"), ("random_rows", "transformer")])
def test_untrained_rows_stay_fixed(toy_root, handling, model):
    ds = load_dataset("toy", toy_root)
    l2i = label_index(ds)
    tr, dv, te = (toks([d["text"] for d in ds[s]]) for s in ("train", "dev", "test"))
    y = lambda s: np.array([l2i[d["label"]] for d in ds[s]])
    vocab = build_vocab(handling, tr, dv, te)
    train_ids, dev_ids = encode_all(vocab, tr, 256), encode_all(vocab, dv, 256)
    m = build_scratch(model, vocab.n_rows, 3, frozen_rows=vocab.frozen_rows, heads=2, seed=0)
    init = m.emb.weight.detach().clone()
    fit_scratch(m, train_ids, y("train"), dev_ids, y("dev"), vocab=vocab, max_epochs=4,
                device="cpu", seed=0)
    now = m.emb.weight.detach()
    random_rows = np.where(vocab.row_random())[0]
    assert handling == "zero" or len(random_rows) > 0
    if len(random_rows):
        assert torch.equal(now[random_rows], init[random_rows])  # bit-identical
    trained = np.where(vocab.trained)[0]
    assert not torch.equal(now[trained], init[trained])  # training does change the others
    if handling == "zero":
        assert torch.count_nonzero(now[1]) == 0
    assert torch.count_nonzero(now[0]) == 0


def test_coverage_hand_example():
    train = ["a a a a a a b b c"]
    test = ["a b c d", "a a d e"]
    tr_tok = toks(train)
    tc = count_tokens(tr_tok)
    var = cov.word_variant(test)
    exp = {  # handling: (oov, random_mass)
        "random_rows": (3 / 8, 3 / 8), "unk_untrained": (3 / 8, 3 / 8),
        "unk_trained": (4 / 8, 0.0), "zero": (3 / 8, 0.0)}
    for h, (oov, rm) in exp.items():
        v = build_vocab(h, tr_tok, [], toks(test))
        out = cov.word_coverage(v, tc, var)
        assert out["oov_rate"] == pytest.approx(oov), h
        assert out["random_mass"] == pytest.approx(rm), h
    v = build_vocab("random_rows", tr_tok, [], toks(test))
    out = cov.word_coverage(v, tc, var)
    assert out["under5_rate"] == pytest.approx(5 / 8)
    assert out["under20_rate"] == pytest.approx(1.0)
    assert out["type_oov_rate"] == pytest.approx(2 / 5)
    assert out["fertility"] == pytest.approx(1.0) and out["cont_word_rate"] == 0.0
    assert out["trunc_rate"] == 0.0
    # subword_compose: unseen words are composed, not random
    v = build_vocab("subword_compose", tr_tok, [], toks(test))
    assert cov.word_coverage(v, tc, var)["random_mass"] == 0.0
    # segmentation and truncation
    var2 = cov.word_variant(["x, y", "a b c d e f"], max_len=5)
    out2 = cov.word_coverage(v, tc, var2)
    assert out2["fertility"] == pytest.approx(1.0)  # alphabetic words only
    assert out2["cont_word_rate"] == 0.0
    assert out2["trunc_rate"] == pytest.approx(0.5)  # 1 of 2 docs is longer than 5 units
    assert sum(var2["counter"].values()) == 3 + 5  # counts use the first 5 units per doc
    # subword units per alphabetic word, from offsets (punctuation is ignored)
    assert cov.units_per_alpha_word("unbelievable, ok", [(0, 5), (5, 12), (12, 13), (14, 16)]) == [2, 1]
    seg = cov.segmentation_stats([2, 1, 1, 1], [3, 300], 256)
    assert seg["fertility"] == pytest.approx(1.25) and seg["cont_word_rate"] == pytest.approx(0.25)
    assert seg["trunc_rate"] == pytest.approx(0.5)


def test_jsd_and_zipf():
    from collections import Counter
    assert cov.jsd(Counter(a=3, b=1), Counter(a=3, b=1)) == pytest.approx(0.0)
    assert cov.jsd(Counter(a=3), Counter(b=1)) == pytest.approx(1.0)
    assert cov.zipf_alpha(Counter({str(i): int(1000 / (i + 1)) for i in range(200)})) == pytest.approx(1.0, abs=0.1)


def test_extend_vocab_random_rows():
    tr = [["a", "b"]]
    v = build_vocab("random_rows", tr, [], [["a", "q"]])
    v2 = extend_vocab(v, [["zzzzz", "a"]])
    assert v2.n_rows == v.n_rows + 1 and v2.row_random()[v2.stoi["zzzzz"]]
    assert extend_vocab(build_vocab("zero", tr), [["zzzzz"]]).n_rows == 4


def test_sparse_coverage(toy_root):
    ds = load_dataset("toy", toy_root)
    train = [d["text"] for d in ds["train"]]
    test = [d["text"] for d in ds["test"]]
    out = cov.sparse_coverage(cov.sparse_train_hash("tfidf_word", train), cov.sparse_variant("tfidf_word", test))
    assert 0 < out["oov_rate"] < 1 and out["random_mass"] == 0.0 and out["fertility"] is None
    # hand-made example; min_df=2 for tfidf_word (unigrams and bigrams)
    tr = ["alpha beta", "alpha gamma"]   # alpha df 2 (kept, count 2); beta, gamma, bigrams df 1 (not kept)
    te = ["alpha delta"]                 # units: alpha, delta, "alpha delta" -> only alpha covered
    o = cov.sparse_coverage(cov.sparse_train_hash("tfidf_word", tr), cov.sparse_variant("tfidf_word", te))
    assert abs(o["oov_rate"] - 2 / 3) < 1e-9 and abs(o["under5_rate"] - 1.0) < 1e-9
    assert abs(o["type_oov_rate"] - 2 / 3) < 1e-9 and 0 < o["jsd_train_test"] <= 1
    # counts_word: min_df=1, so beta is a feature
    o2 = cov.sparse_coverage(cov.sparse_train_hash("counts_word", tr), cov.sparse_variant("counts_word", ["beta delta"]))
    assert abs(o2["oov_rate"] - 0.5) < 1e-9


def test_trained_rows_occur_in_train_ids():
    # a long doc: words after position 5 must not count as trained (units are cut to max_len first)
    docs = [["a", "b", "c", "d", "e", "tail1", "tail2"], ["a", "b", "c", "d", "e", "tail1"]]
    cut = [d[:5] for d in docs]
    for h in ("zero", "unk_untrained", "unk_trained", "random_rows"):
        v = build_vocab(h, cut, [], [["a", "tail1"]])
        ids = {i for d in encode_all(v, cut, 5) for i in d}
        assert {i for i in np.where(v.trained)[0]} <= ids, h
        assert "tail2" not in v.stoi or h == "random_rows"


def test_random_rows_with_cap_is_refused():
    with pytest.raises(ValueError):
        build_vocab("random_rows", [["a", "b"]], [], [["c"]], vocab_cap=1)


def test_macro_f1_uses_labels_of_y_true():
    from repcov.models import macro_f1
    assert macro_f1([0, 0, 1, 1], [0, 2, 1, 1]) == pytest.approx(0.8333, abs=1e-3)


def test_cnn_logits_do_not_depend_on_padding():
    from repcov.models import build_scratch
    from repcov.train import collate
    m = build_scratch("cnn", 50, 3, seed=0)
    with torch.no_grad():
        for c in m.convs:
            c.bias.fill_(0.5)
    m.eval()
    docs = [[5, 6], [7, 8, 9, 10, 11, 12, 13], [4] * 30]  # shorter than width, medium, long
    with torch.no_grad():
        alone = [m(collate([d], [0])) for d in docs]
        batch = m(collate(docs, [0, 1, 2]))
        padded = m(torch.nn.functional.pad(collate([docs[0]], [0]), (0, 40)))
    for i, a in enumerate(alone):
        assert torch.allclose(a[0], batch[i], atol=1e-6)
    assert torch.allclose(alone[0], padded, atol=1e-6)
