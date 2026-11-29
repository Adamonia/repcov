"""HF fine-tune and frozen paths with a tiny random model and a local tokenizer (no download)."""
import json

import pytest

pytest.importorskip("transformers")
from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

from repcov import run
from repcov.data import load_dataset


@pytest.fixture(scope="module")
def tiny_dir(toy_root, tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_bert")
    ds = load_dataset("toy", toy_root)
    texts = [x["text"] for x in ds["train"]]
    wp = BertWordPieceTokenizer(lowercase=True)
    wp.train_from_iterator(texts, vocab_size=300, min_frequency=1, show_progress=False)
    wp.save_model(str(d))  # writes vocab.txt
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(d)
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=64, max_position_embeddings=300)
    BertModel(cfg).save_pretrained(d)
    return d


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def test_finetune(toy_root, tiny_dir, tmp_path):
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0, 0.2], "train_frac": 0.5, "seed": 0},
         "blocks": [{"name": "P1", "rep": str(tiny_dir), "model": "finetune"}]}
    out = tmp_path / "ft.jsonl"
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    rows = read(out)
    assert len(rows) == 2 and rows[0]["rep_family"] == "pretrained" and rows[0]["handling"] == "pretrained"
    assert rows[0]["n_params"] > 0 and rows[0]["epochs_run"] >= 1 and rows[0]["random_mass"] == 0.0
    assert rows[0]["fertility"] >= 1.0 and rows[1]["oov_rate"] is not None


def test_frozen(toy_root, tiny_dir, tmp_path):
    from sentence_transformers import SentenceTransformer, models
    st_dir = tmp_path / "st"
    word = models.Transformer(str(tiny_dir), max_seq_length=64)
    pool = models.Pooling(word.get_word_embedding_dimension(), "mean")
    SentenceTransformer(modules=[word, pool]).save(str(st_dir))
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0, 0.2], "train_frac": 1.0, "seed": 0},
         "blocks": [{"name": "P2", "rep": str(st_dir), "model": "frozen_lr"}]}
    out = tmp_path / "fz.jsonl"
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    rows = read(out)
    assert len(rows) == 2 and rows[0]["rep_family"] == "frozen" and rows[0]["status"] == "ok"
    assert 0 <= rows[0]["macro_f1"] <= 1 and rows[0]["n_params"] > 0


def test_frozen_embedding_cache(toy_root, tiny_dir, tmp_path, monkeypatch):
    from sentence_transformers import SentenceTransformer, models
    from repcov import embcache, models as rmodels
    monkeypatch.setenv("REPCOV_CACHE", str(tmp_path / "cache"))
    st_dir = tmp_path / "st"
    word = models.Transformer(str(tiny_dir), max_seq_length=64)
    SentenceTransformer(modules=[word, models.Pooling(word.get_embedding_dimension(), "mean")]).save(str(st_dir))
    mk = lambda f: {"defaults": {"datasets": ["toy"], "corruption": [0.0, 0.2], "train_frac": f, "seed": 0},
                    "blocks": [{"name": "P2", "rep": str(st_dir), "model": "frozen_lr"}]}
    out = tmp_path / "c.jsonl"
    assert run.run_grid(mk(0.5), out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    files = sorted(p.name for p in embcache.folder("toy", str(st_dir)).iterdir())
    assert "train_rho0.npy" in files and "dev_rho0.npy" in files and "test_rho0.npy" in files
    assert "test_rho0.2_seed0.npy" in files and "info.json" in files
    # second fraction: no encoder may be loaded and nothing may be embedded again
    def no_load(*a, **k):
        raise AssertionError("encoder loaded although embeddings are cached")
    monkeypatch.setattr(rmodels, "load_sentence_encoder", no_load)
    assert run.run_grid(mk(1.0), out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    rows = read(out)
    assert len(rows) == 4 and all(r["status"] == "ok" and r["n_params"] > 0 for r in rows)
    assert rows[0]["n_train_used"] == 45 and rows[2]["n_train_used"] == 90


def test_frozen_prefix_applied(toy_root, tiny_dir, tmp_path, monkeypatch):
    from sentence_transformers import SentenceTransformer, models
    from repcov import models as rmodels
    monkeypatch.setenv("REPCOV_CACHE", str(tmp_path / "cache"))
    st_dir = tmp_path / "multilingual-e5-tiny"  # name matches the e5 prefix rule
    word = models.Transformer(str(tiny_dir), max_seq_length=64)
    SentenceTransformer(modules=[word, models.Pooling(word.get_embedding_dimension(), "mean")]).save(str(st_dir))
    seen = []
    real = rmodels.embed_texts
    monkeypatch.setattr(rmodels, "embed_texts", lambda enc, texts, **k: (seen.append(texts[0]), real(enc, texts, **k))[1])
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0], "train_frac": 1.0, "seed": 0},
         "blocks": [{"name": "P2", "rep": str(st_dir), "model": "frozen_lr"}]}
    assert run.run_grid(g, tmp_path / "p.jsonl", root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    assert seen and all(t.startswith("query: ") for t in seen)
