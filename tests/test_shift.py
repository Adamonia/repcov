"""Natural domain shifts: level -1 scores test_in and data preparation."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import write_dataset
from repcov import run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_prep"))


def read(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


@pytest.fixture(scope="module")
def shift_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("shift")
    same = write_dataset(root, "p1__a__to__b")  # test_in = test: level -1 and level 0 must agree
    shutil.copy(same / "test.jsonl", same / "test_in.jsonl")
    other = write_dataset(root, "p1__b__to__a")  # test_in = test with rotated labels: level -1 must be worse
    rot = {"A": "B", "B": "C", "C": "A"}
    with open(other / "test_in.jsonl", "w", encoding="utf-8") as f:
        for d in read(other / "test.jsonl"):
            f.write(json.dumps(dict(d, label=rot[d["label"]])) + "\n")
    return root


def grid(datasets, blocks):
    return {"defaults": {"datasets": datasets, "corruption": [-1.0, 0.0], "train_frac": 1.0, "seed": 0},
            "blocks": blocks}


def test_level_minus_one_scores_test_in(shift_root, tmp_path):
    g = grid(["@local_datasets"], [{"name": "S1", "rep": "tfidf_word", "model": "lr"},
                                   {"name": "E1", "rep": "word", "model": "pool", "handling": "zero"}])
    assert len(run.expand_grid(g, registry={"datasets": [{"name": "elsewhere"}]}, root=shift_root)) == 4
    out = tmp_path / "s.jsonl"
    assert run.run_grid(g, out, root=shift_root, device="cpu", log=lambda m: None) == (4, 0)
    rows = read(out)
    assert {r["corruption"] for r in rows} == {-1.0, 0.0}
    f1 = {(r["dataset"], r["rep"], r["corruption"]): r["macro_f1"] for r in rows}
    for rep in ("tfidf_word", "word"):
        assert f1[("p1__a__to__b", rep, -1.0)] == pytest.approx(f1[("p1__a__to__b", rep, 0.0)])
    assert f1[("p1__b__to__a", "tfidf_word", -1.0)] < f1[("p1__b__to__a", "tfidf_word", 0.0)] - 0.5


def test_level_minus_one_needs_test_in(toy_root, tmp_path):
    g = grid(["toy"], [{"name": "S1", "rep": "tfidf_word", "model": "lr"}])
    out = tmp_path / "e.jsonl"
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (0, 1)
    assert "test_in" in read(out)[0]["error"]


def test_shift_grid_has_the_planned_runs():
    import yaml
    g = yaml.safe_load((ROOT / "configs" / "shift.yaml").read_text(encoding="utf-8"))
    g["defaults"]["datasets"] = ["x"]
    reg = {"models": [{"name": n, "hf_id": n} for n in ("roberta_base", "xlm_roberta_base",
                                                          "qwen3_embedding_0_6b", "bge_base_en_v1_5",
                                                          "multilingual_e5_base")]}
    runs = run.expand_grid(g, registry=reg)
    assert len(runs) == 114 and all(levels == [-1.0, 0.0] for _, _, levels in runs)


def test_write_shift_dedupes_and_writes_meta(tmp_path):
    import shifts

    def rs(prefix, texts, labels):
        return [{"id": f"{prefix}{i}", "text": t, "label": l} for i, (t, l) in enumerate(zip(texts, labels))]
    lab = ["neg", "pos"] * 10
    src = shifts.Domain("s", "en", "dom s", ["neg", "pos"], rs("tr", [f"s{i}" for i in range(20)], lab),
                        rs("dv", [f"d{i}" for i in range(20)], lab), rs("te", [f"s{i}" for i in range(10)] +
                                                                    [f"u{i}" for i in range(10)], lab), "url-s")
    tgt = shifts.Domain("t", "en", "dom t", ["pos", "neg"], [], [],
                        rs("te", [f"d{i}" for i in range(4)] + [f"t{i}" for i in range(16)], lab), "url-t")
    meta = shifts.write_shift("p", "B", src, tgt, out_root=tmp_path)
    assert meta["name"] == "p__s__to__t" and meta["n_test"] == 16 and meta["n_test_in"] == 10
    folder = tmp_path / meta["name"]
    assert {p.name for p in folder.iterdir()} == {"train.jsonl", "dev.jsonl", "test.jsonl", "test_in.jsonl",
                                                  "meta.json"}
    from repcov.data import label_index, load_dataset
    ds = load_dataset(meta["name"], tmp_path)
    assert len(ds["test_in"]) == 10 and set(label_index(ds)) == {"neg", "pos"}
    bad = shifts.Domain("t", "en", "x", ["a", "b"], [], [], rs("te", ["q"], ["a"]), "")
    with pytest.raises(ValueError):
        shifts.write_shift("p", "B", src, bad, out_root=tmp_path)
