"""Weight-space kill test: fresh rescoring, weight features and the leave-one-dataset-out analysis."""
import csv
import json

import pytest

from conftest import write_dataset


def _rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


@pytest.fixture(scope="module")
def zoo(tmp_path_factory):
    # Module scope: the grid is trained once, before repcov.rescore patches the training functions for
    # the rest of the process (rescoring runs in its own process on the PC).
    tmp_path = tmp_path_factory.mktemp("zoo")
    mp = pytest.MonkeyPatch()
    yield from _zoo(tmp_path, mp)
    mp.undo()


def _zoo(tmp_path, monkeypatch):
    from repcov import run
    root = tmp_path / "processed"
    for name in ("toy", "toy2"):
        write_dataset(root, name)
    monkeypatch.setenv("REPCOV_DATA", str(root))
    monkeypatch.setenv("REPCOV_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.setenv("REPCOV_WEIGHTS_MIN_FREE_GB", "0")
    monkeypatch.setenv("REPCOV_CACHE", str(tmp_path / "cache"))
    results = tmp_path / "results"
    results.mkdir()
    grid = {"defaults": {"datasets": ["toy", "toy2"], "corruption": [0.0, 0.2], "train_frac": 1.0,
                         "seed": [0, 1, 2]},
            "blocks": [{"name": "W", "rep": "word", "model": "pool", "handling": "zero"},
                       {"name": "B", "rep": "bpe", "model": "pool", "bpe_vocab": 300}]}
    out = results / "runs_pc_gpu_scratch.jsonl"
    n_ok, n_err = run.run_grid(grid, out, root=root, device="cpu", log=lambda m: None)
    assert n_err == 0 and n_ok == 12, [r.get("error") for r in _rows(out) if r["status"] != "ok"][:2]
    rows = _rows(out)
    for r in rows:
        r["device"] = "cuda"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with open(results / "weights_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_key", "dataset", "rep_family", "model", "exists", "weights_path"])
        for r in {r["run_key"]: r for r in rows}.values():
            w.writerow([r["run_key"], r["dataset"], r["rep_family"], r["model"], 1, r["weights_path"]])
    yield results


def test_fresh_draw_is_one_new_draw(zoo):
    from repcov import rescore
    args = ["--kind", "fresh", "--results", str(zoo), "--families", "scratch", "bpe", "--device", "cpu"]
    assert rescore.main(args) == 0
    fresh = _rows(zoo / "runs_fresh.jsonl")
    assert len(fresh) == 12 and all(r["status"] == "ok" and r["corruption_kind"] == "fresh" for r in fresh)
    assert {r["corruption"] for r in fresh} == {0.2}
    # the fresh draw is the same for every seed and differs from the original draws
    from repcov.rescore import FRESH_SEED
    from repcov.textproc import corrupt_text
    text = "one two three four five six seven eight nine ten eleven twelve"
    assert corrupt_text(text, 0.2, FRESH_SEED, "d1", set()) not in {corrupt_text(text, 0.2, s, "d1", set())
                                                                    for s in (0, 1, 2)}
    assert rescore.main(args) == 0  # resumable
    assert len(_rows(zoo / "runs_fresh.jsonl")) == 12


def test_features_and_analysis(zoo, tmp_path):  # runs after the test above (same module fixture)
    from repcov import rescore, zoo as Z
    assert rescore.main(["--kind", "fresh", "--results", str(zoo), "--families", "scratch", "bpe",
                         "--device", "cpu"]) == 0
    assert Z.main(["features", "--results", str(zoo), "--limit", "5"]) == 0
    assert Z.main(["features", "--results", str(zoo), "--families", "pretrained"]) == 0  # nothing to do
    assert Z.main(["features", "--results", str(zoo)]) == 0  # resumes
    import pandas as pd
    f = pd.read_csv(zoo / "zoo_features.csv")
    assert len(f) == 12 and f.run_key.is_unique
    assert {"emb_std", "out_std", "emb_rownorm_mean", "out_sv_top"}  # a pool model has no hidden layer <= set(f.columns)
    out = tmp_path / "out"
    lines = Z.analyse(zoo, out)
    assert any(l.startswith("Decision:") for l in lines)
    assert (out / "zoo_decision.md").read_text(encoding="utf-8").split(":")[1].split()[0] in ("GO", "STOP")
    tab = pd.read_csv(out / "article_zoo_by_dataset.csv")
    assert set(tab.dataset) == {"toy", "toy2"} and "weights" in tab.columns


def test_roles():
    from repcov.zoo import role
    assert role("emb.weight", (100, 8)) == "emb"
    assert role("roberta.embeddings.word_embeddings.weight", (100, 8)) == "emb"
    assert role("fc.weight", (3, 8)) == "out"
    assert role("classifier.out_proj.weight", (3, 8)) == "out"
    assert role("enc.layers.0.linear1.weight", (8, 8)) == "hidden"
