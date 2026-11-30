import json

import pytest

from repcov import run

SCHEMA = run.SCHEMA_FIELDS


def grid(corr=(0.0, 0.2)):
    return {
        "defaults": {"datasets": ["toy"], "corruption": list(corr), "train_frac": 1.0,
                     "seed": 0, "emb_init_std": 1.0},
        "blocks": [
            {"name": "S", "rep": "tfidf_word", "model": "lr"},
            {"name": "P", "rep": "word", "model": "pool", "handling": "zero"},
        ],
    }


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(run, "MAX_EPOCHS", {"pool": 2, "cnn": 2, "transformer": 2})
    monkeypatch.setattr(run, "MIN_STEPS", 1)


def test_end_to_end_and_resume(toy_root, tmp_path):
    out = tmp_path / "r.jsonl"
    msgs = []
    assert run.run_grid(grid(), out, root=toy_root, device="cpu", log=msgs.append) == (2, 0)
    rows = read(out)
    assert len(rows) == 4  # 2 runs x 2 corruption levels
    for r in rows:
        assert set(r) == set(SCHEMA)
        assert r["status"] == "ok" and 0 <= r["macro_f1"] <= 1 and 0 <= r["accuracy"] <= 1
        assert r["run_key"] and r["n_train_used"] == 90 and r["n_classes"] == 3
        assert r["domain"] == "synthetic" and r["train_time_s"] > 0
        assert r["oov_rate"] is not None and r["jsd_train_test"] is not None
        assert r["zipf_alpha"] is not None and r["domain_specificity"] is not None
    sparse = [r for r in rows if r["model"] == "lr"]
    pool = [r for r in rows if r["model"] == "pool"]
    assert {r["rep_family"] for r in sparse} == {"sparse"} and sparse[0]["handling"] == "none"
    assert pool[0]["handling"] == "zero" and pool[0]["emb_init_std"] == 1.0
    assert pool[0]["epochs_run"] <= 2 and pool[0]["n_params"] > 0
    assert sorted(r["corruption"] for r in pool) == [0.0, 0.2]
    assert pool[1]["oov_rate"] >= pool[0]["oov_rate"]
    assert any("ETA" in m for m in msgs)
    # resume: nothing runs again
    n_before = len(rows)
    assert run.run_grid(grid(), out, root=toy_root, device="cpu", log=lambda m: None) == (0, 0)
    assert len(read(out)) == n_before


def test_run_key_ignores_corruption_and_dedups():
    a = run.normalize(dict(dataset="toy", rep="word", model="pool", handling="zero"))
    keys = {run.run_key(a)}
    g = grid()
    g["blocks"].append(dict(g["blocks"][0]))  # same block twice
    g["blocks"].append({"name": "S2", "rep": "tfidf_word", "model": "lr", "seed": [0, 1]})
    runs = run.expand_grid(g, registry={})
    assert len(runs) == 2  # sparse f=1.0 uses seed 0 only, duplicates removed
    assert run.run_key(runs[1][1]) in keys
    c2 = dict(a, seed=1)
    assert run.run_key(c2) != run.run_key(a)
    assert run.run_key(dict(a, emb_init_std=0.02)) != run.run_key(a)


def test_error_row_and_missing_dataset(toy_root, tmp_path, monkeypatch):
    out = tmp_path / "e.jsonl"
    g = grid()
    g["defaults"]["datasets"] = ["toy", "does_not_exist"]
    def boom(*a, **k):
        raise ValueError("boom")
    monkeypatch.setattr(run, "execute", boom)
    msgs = []
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=msgs.append) == (0, 2)
    rows = read(out)
    assert len(rows) == 4 and all(r["status"] == "error" and "boom" in r["error"] for r in rows)
    assert all(r["dataset"] == "toy" for r in rows)
    assert any("does_not_exist" in m and "missing" in m for m in msgs)
    monkeypatch.undo()
    monkeypatch.setattr(run, "MAX_EPOCHS", {"pool": 1, "cnn": 1, "transformer": 1})
    monkeypatch.setattr(run, "MIN_STEPS", 1)
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (0, 0)
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None,
                        retry_errors=True) == (2, 0)


def test_other_families_and_list(toy_root, tmp_path):
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0, 0.1], "train_frac": 0.5, "seed": 1},
         "blocks": [
             {"name": "E2", "rep": "word_subword", "model": "pool"},
             {"name": "E3", "rep": "word", "model": "cnn", "handling": "random_rows", "emb_init_std": 0.02},
             {"name": "E4", "rep": "word", "model": "transformer", "heads": 2, "handling": "unk_trained"},
             {"name": "B1", "rep": "bpe", "model": "transformer", "heads": 4, "bpe_vocab": 1000},
             {"name": "S3", "rep": "counts_word", "model": "nb"},
             {"name": "S2", "rep": "tfidf_char", "model": "lr"}]}
    out = tmp_path / "o.jsonl"
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (6, 0)
    rows = read(out)
    assert {r["rep_family"] for r in rows} == {"sparse", "scratch", "bpe"}
    bpe = [r for r in rows if r["rep"] == "bpe"]
    assert bpe[0]["bpe_vocab"] == 1000 and bpe[0]["handling"] == "none" and bpe[0]["heads"] == 4
    assert all(r["n_train_used"] == 45 for r in rows)
    import yaml
    from pathlib import Path
    timing = yaml.safe_load((Path(run.__file__).parents[1] / "configs" / "timing.yaml").read_text())
    run.print_list(run.expand_grid(g, registry={}), timing, "cpu", toy_root)


def test_merge_corruption_levels_and_version_in_key(monkeypatch):
    g = {"defaults": {"datasets": ["toy"], "train_frac": 1.0, "seed": 0},
         "blocks": [{"name": "A", "rep": "tfidf_word", "model": "lr", "corruption": [0.0]},
                    {"name": "B", "rep": "tfidf_word", "model": "lr", "corruption": [0.1, 0.2]}]}
    runs = run.expand_grid(g, registry={})
    assert len(runs) == 1 and runs[0][2] == [0.0, 0.1, 0.2]
    key = run.run_key(runs[0][1])
    monkeypatch.setattr(run, "__version__", "9.9.9")
    assert run.run_key(runs[0][1]) != key
    with pytest.raises(ValueError):
        run.normalize(dict(dataset="toy", rep="word", model="pool", handling="random_rows", vocab_cap=100))


def test_partial_rows_and_atomic_append(toy_root, tmp_path):
    out = tmp_path / "p.jsonl"
    g = grid(corr=(0.0,))
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (2, 0)
    # a new level is added: only the missing level is run and written
    g2 = grid(corr=(0.0, 0.2))
    assert run.run_grid(g2, out, root=toy_root, device="cpu", log=lambda m: None) == (2, 0)
    rows = read(out)
    assert len(rows) == 4 and sorted(r["corruption"] for r in rows if r["model"] == "lr") == [0.0, 0.2]
    # a partial last line (crash) must not swallow the next row
    with open(out, "ab") as f:
        f.write(b'{"run_key": "broken')
    run.append_rows(out, [{"run_key": "x", "corruption": 0.0}])
    assert read_ok(out)[-1]["run_key"] == "x"
    # a key with missing levels is not done
    lv = run.done_levels(out)
    assert run.missing_levels(lv, "x", [0.0, 0.1]) == [0.1]


def read_ok(path):
    out = []
    for l in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def test_exit_code_when_all_fail(toy_root, tmp_path, monkeypatch):
    import yaml
    (tmp_path / "g.yaml").write_text(yaml.safe_dump(grid()), encoding="utf-8")
    monkeypatch.setattr(run, "execute", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    argv = ["--grid", str(tmp_path / "g.yaml"), "--out", str(tmp_path / "o.jsonl"),
            "--device", "cpu", "--data-root", str(toy_root)]
    assert run.main(argv) == 1


def test_sparse_rows_have_dev_f1_and_raw_jsd(toy_root, tmp_path):
    out = tmp_path / "s.jsonl"
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0], "train_frac": 1.0, "seed": 0},
         "blocks": [{"name": "S", "rep": "tfidf_char", "model": "lr"}]}
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    r = read(out)[0]
    assert r["dev_macro_f1"] is not None and 0 <= r["jsd_train_test"] <= 1
    assert r["n_params_trainable_seen"] == r["n_params"]


def test_ft_rule_matches_analysis():
    import analysis.common as ac
    assert ac.FT_RULE == run.FT_RULE


def test_weights_saved_and_recorded(tmp_path, monkeypatch):
    """A scratch run saves its weights and the result rows record the folder."""
    import json as _json
    from repcov import weights
    monkeypatch.setenv("REPCOV_WEIGHTS", str(tmp_path / "w"))
    monkeypatch.setenv("REPCOV_WEIGHTS_MIN_FREE_GB", "0")
    monkeypatch.setenv("REPCOV_SAVE_WEIGHTS", "1")
    d = weights._save({"dataset": "toy"}, "k1", "test", lambda p: (p / "a.bin").write_bytes(b"x" * 10))
    assert d["weights_path"].endswith("k1") and (tmp_path / "w" / "toy" / "k1" / "run.json").exists()
    assert _json.loads((tmp_path / "w" / "toy" / "k1" / "run.json").read_text())["kind"] == "test"
    monkeypatch.setenv("REPCOV_SAVE_WEIGHTS", "0")
    assert weights._save({"dataset": "toy"}, "k2", "test", lambda p: None) == {}
    monkeypatch.setenv("REPCOV_SAVE_WEIGHTS", "1")
    monkeypatch.setenv("REPCOV_WEIGHTS_MIN_FREE_GB", "1e12")
    assert weights._save({"dataset": "toy"}, "k3", "test", lambda p: None) == {}
    def boom(p):
        raise RuntimeError("disk")
    monkeypatch.setenv("REPCOV_WEIGHTS_MIN_FREE_GB", "0")
    assert weights._save({"dataset": "toy"}, "k4", "test", boom) == {}


def test_move_superseded_ft(tmp_path):
    import json as _json
    p = tmp_path / "runs.jsonl"
    rows = [{"model": "finetune", "run_key": "a"}, {"model": "finetune", "run_key": "b", "ft_rule": run.FT_RULE},
            {"model": "pool", "run_key": "c"}]
    p.write_text("".join(_json.dumps(r) + "\n" for r in rows) + "{broken\n", encoding="utf-8")
    assert run.move_superseded_ft(p) == 1
    left = p.read_text(encoding="utf-8").splitlines()
    assert [_json.loads(x)["run_key"] for x in left[:2]] == ["b", "c"] and left[2] == "{broken"
    sup = (tmp_path / "superseded" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert [_json.loads(x)["run_key"] for x in sup] == ["a"]
    assert run.move_superseded_ft(p) == 0
    assert run.move_superseded_ft(tmp_path / "missing.jsonl") == 0
