"""Deletion and masking control (repcov.masking): text versions, masks and an end-to-end run on toy data."""
import json

import pytest

from conftest import write_dataset
from repcov import masking as M
from repcov.realword import corrupt_text_real
from repcov.textproc import corrupt_text

TEXT = "The patient got a new stent, after the second heart attack in 2019 ."


def test_versions_match_the_corruptions():
    forbidden = {"the", "patient"}
    for seed in range(5):
        text, spans = M.corrupt_pseudo(TEXT, 0.3, seed, "d1", forbidden)
        assert text == corrupt_text(TEXT, 0.3, seed, "d1", forbidden)
        new = [text[a:b] for a, b in spans]
        assert new and all(w.isalpha() and w not in TEXT.split() for w in new)
        words = ["licensee", "warranty", "indemnity"]
        rtext, rspans = M.corrupt_real(TEXT, 0.3, seed, "d1", words)
        assert rtext == corrupt_text_real(TEXT, 0.3, seed, "d1", words)
        assert [rtext[a:b] for a, b in rspans] and all(rtext[a:b] in words for a, b in rspans)
        assert len(rspans) == len(spans)
        kept = M.delete_words(TEXT, 0.3, seed, "d1").split()
        assert len(kept) == len(TEXT.split()) - len(spans)
    assert M.corrupt_pseudo(TEXT, 0.0, 1, "d", set()) == (TEXT, [])
    assert M.delete_words(TEXT, 0.0, 1, "d") == TEXT


def test_unseen_spans_and_drop():
    units = M.train_units(["the patient got a stent", "a heart attack ."])
    spans = M.unseen_spans(TEXT, units)
    got = [TEXT[a:b] for a, b in spans]
    assert got == ["new", "after", "second", "in"]  # "The" and "stent," are seen; numbers and "." never count
    assert M.drop_spans(TEXT, spans) == "The patient got a stent, the heart attack 2019 ."
    assert M.overlaps(4, 8, [(0, 5)]) and not M.overlaps(5, 8, [(0, 5)]) and not M.overlaps(3, 3, [(0, 5)])
    assert list(M.hits([(4, 8), (5, 8), (3, 3)], [(0, 5)])) == [True, False, False]
    assert list(M.hits([(0, 2)], [])) == [False]


def _rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "processed"
    write_dataset(root, "toy")
    write_dataset(root, "toy_out")
    monkeypatch.setenv("REPCOV_DATA", str(root))
    monkeypatch.setenv("REPCOV_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.setenv("REPCOV_WEIGHTS_MIN_FREE_GB", "0")
    monkeypatch.setenv("REPCOV_CACHE", str(tmp_path / "cache"))
    from repcov import realword
    monkeypatch.setattr(realword, "lexicon", lambda name, *a, **k: {"words": [
        ["licensee", 9, "law"], ["warranty", 7, "law"], ["autoradiography", 5, "med"]]})
    monkeypatch.setattr(M, "SHIFT_SOURCE", "toy")
    monkeypatch.setattr(M, "SHIFT_TARGET", "toy_out")
    return root


def _grid(root, results, tiny_dir, frozen_dir=None):
    from repcov import run
    results.mkdir(exist_ok=True)
    base = {"datasets": ["toy"], "corruption": [0.0, 0.2], "train_frac": 1.0, "seed": 0}
    plans = {
        "runs_pc_gpu_pretrained.jsonl": [{"name": "P1", "rep": str(tiny_dir), "model": "finetune"}],
        "runs_pc_gpu_scratch.jsonl": [{"name": "B1", "rep": "bpe", "model": "pool", "bpe_vocab": 300},
                                      {"name": "B2", "rep": "bpe", "model": "transformer", "heads": 2,
                                       "bpe_vocab": 300}],
        "runs_pc_cpu_sparse.jsonl": [{"name": "S1", "rep": "tfidf_word", "model": "lr"}],
    }
    if frozen_dir:
        plans["runs_pc_gpu_pretrained.jsonl"].append({"name": "P2", "rep": str(frozen_dir), "model": "frozen_lr"})
    for name, blocks in plans.items():
        out = results / name
        n_ok, n_err = run.run_grid({"defaults": base, "blocks": blocks}, out, root=root, device="cpu",
                                   log=lambda m: None)
        assert n_err == 0 and n_ok == len(blocks)
        rows = _rows(out)
        for r in rows:  # the masking control reads the runs of the GPU PC only
            if r["rep_family"] in ("scratch", "bpe", "pretrained"):
                r["device"] = "cuda"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {(r["run_key"], r["corruption"]): r["macro_f1"] for f in plans for r in _rows(results / f)}


def test_corrupt_and_shift_end_to_end(env, tiny_dir, tmp_path):
    results = tmp_path / "results"
    grid = _grid(env, results, tiny_dir)
    out = results / "masking.jsonl"
    args = ["--results", str(results), "--out", str(out), "--device", "cpu"]
    assert M.main(["--experiment", "corrupt", "--families", "pretrained", "bpe", "sparse"] + args) == 0
    rows = [r for r in _rows(out) if r["experiment"] == "corrupt"]
    assert all(r["status"] == "ok" for r in rows)
    by = {}
    for r in rows:
        by.setdefault(r["source_run_key"], {})[r["condition"]] = r
    assert len(by) == 4 and all(set(v) == set(M.CORRUPT) for v in by.values())
    for key, c in by.items():
        fam = c["clean|none"]["family"]
        tol = 0.0 if fam == "sparse" else 0.05  # neural weights are saved in float16
        assert abs(c["clean|none"]["macro_f1"] - grid[(key, 0.0)]) <= tol
        assert abs(c["pseudo|none"]["macro_f1"] - grid[(key, 0.2)]) <= tol
        assert c["clean|none"]["masked_share"] == 0 and c["clean|none"]["flip_rate"] == 0
        assert 0 < c["pseudo|inserted"]["masked_share"] <= 1
        assert c["pseudo|unseen"]["masked_share"] >= c["pseudo|inserted"]["masked_share"] - 1e-9
        assert c["clean|none"]["n_docs"] == c["clean|none"]["n_test"] == 45
        if fam == "sparse":  # masking the inserted words = deleting them
            assert c["pseudo|inserted"]["macro_f1"] == pytest.approx(c["delete|none"]["macro_f1"])
    # resumable: a second call does nothing
    n = len(_rows(out))
    assert M.main(["--experiment", "corrupt", "--families", "pretrained", "bpe", "sparse"] + args) == 0
    assert len(_rows(out)) == n

    assert M.main(["--experiment", "shift"] + args) == 0
    shift = [r for r in _rows(out) if r["experiment"] == "shift"]
    assert {r["condition"] for r in shift} == set(M.SHIFT) and all(r["status"] == "ok" for r in shift)
    assert len({r["source_run_key"] for r in shift}) == 4

    from analysis import masking as A
    lines = A.run(str(tmp_path / "out"), str(results))
    assert any(l.startswith("Decision:") for l in lines)
    text = (tmp_path / "out" / "masking_decision.md").read_text(encoding="utf-8")
    assert text.split(":")[1].split()[0] in ("GO", "STOP", "UNDECIDED")
    for name in ("article_masking_conditions", "article_masking_tests", "article_shift"):
        assert (tmp_path / "out" / f"{name}.csv").is_file()


def test_frozen_encoder_masking(env, tiny_dir, tmp_path):
    pytest.importorskip("sentence_transformers")
    from sentence_transformers import SentenceTransformer, models
    st_dir = tmp_path / "st"
    word = models.Transformer(str(tiny_dir), max_seq_length=64)
    SentenceTransformer(modules=[word, models.Pooling(word.get_word_embedding_dimension(), "mean")]).save(str(st_dir))
    results = tmp_path / "results"
    grid = _grid(env, results, tiny_dir, frozen_dir=st_dir)
    out = results / "masking.jsonl"
    assert M.main(["--experiment", "corrupt", "--families", "frozen", "--results", str(results),
                   "--out", str(out), "--device", "cpu"]) == 0
    rows = _rows(out)
    assert {r["condition"] for r in rows} == set(M.CORRUPT) and all(r["status"] == "ok" for r in rows)
    c = {r["condition"]: r for r in rows}
    key = rows[0]["source_run_key"]
    assert abs(c["clean|none"]["macro_f1"] - grid[(key, 0.0)]) <= 0.02
    assert 0 < c["pseudo|inserted"]["masked_share"] <= 1


def test_list_and_selection(env, tiny_dir, tmp_path, capsys):
    results = tmp_path / "results"
    _grid(env, results, tiny_dir)
    assert M.main(["--experiment", "corrupt", "--list", "--results", str(results)]) == 0
    assert "corrupt: 3 runs, 0 done, 3 to do" in capsys.readouterr().out  # pretrained + 2 BPE by default
    sel = M.select_runs(results, "corrupt", ["pretrained", "bpe", "sparse"])
    assert [r["rep_family"] for r in sel] == ["pretrained", "bpe", "bpe", "sparse"]
