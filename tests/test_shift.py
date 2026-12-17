"""Natural domain shifts (PROTOCOL item 16): level -1 scores test_in, data prep, analysis."""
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
    assert len(runs) == 113 and all(levels == [-1.0, 0.0] for _, _, levels in runs)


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


# ------------------------------------------------------------------ analysis

def setups():
    """Setups of shift.yaml as result rows (design columns only)."""
    out = []
    for model, hands in (("pool", ["random_rows", "unk_untrained", "unk_trained", "zero"]),
                         ("cnn", ["random_rows", "unk_trained", "zero"]),
                         ("transformer", ["random_rows", "unk_untrained", "unk_trained", "zero"])):
        for h in hands:
            for s in (1.0, 0.02):
                out.append(dict(rep_family="scratch", rep="word", model=model, handling=h, emb_init_std=s,
                                heads=4 if model == "transformer" else None))
    out.append(dict(rep_family="scratch", rep="word_subword", model="pool", handling="subword_compose"))
    for model in ("pool", "transformer"):
        for h in ("unk_trained", "zero"):
            for cap in (2000, 10000):
                out.append(dict(rep_family="scratch", rep="word", model=model, handling=h, emb_init_std=1.0,
                                vocab_cap=cap, heads=4 if model == "transformer" else None))
        for v in (1000, 8000, 32000):
            out.append(dict(rep_family="bpe", rep="bpe", model=model, bpe_vocab=v,
                            heads=4 if model == "transformer" else None))
    for rep, model in (("tfidf_word", "lr"), ("tfidf_char", "lr"), ("counts_word", "nb")):
        out.append(dict(rep_family="sparse", rep=rep, model=model))
    out.append(dict(rep_family="frozen", rep="Qwen/Qwen3-Embedding-0.6B", model="frozen_lr"))
    out.append(dict(rep_family="pretrained", rep="roberta-base", model="finetune", ft_rule="v2_max10ep_p2"))
    return out


def rows_for(datasets, levels, rng, noise):
    rows = []
    for i, s in enumerate(setups()):
        loss = 0.05 + 0.004 * i  # the same order of robustness in both files
        for d in datasets:
            for seed in (0, 1):
                key = f"{d}|{i}|{seed}"
                for lev, f1 in zip(levels, (0.8, 0.8 - loss - noise * rng.standard_normal())):
                    rows.append({**s, "dataset": d, "corruption": lev, "macro_f1": f1, "seed": seed,
                                 "train_frac": 1.0, "status": "ok", "run_key": key})
    return rows


def test_shift_analysis_end_to_end(tmp_path):
    from analysis import shift
    rng = np.random.default_rng(0)
    res = tmp_path / "results"
    res.mkdir()
    with open(res / "runs.jsonl", "w") as f:
        for r in rows_for([f"d{k}" for k in range(5)], (0.0, 0.2), rng, 0.0005):
            f.write(json.dumps(r) + "\n")
    sh = res / "runs_shift.jsonl"
    names = ["p1__a__to__b", "p1__b__to__a", "p2__c__to__d", "p3__e__to__f", "p3__f__to__e"]
    with open(sh, "w") as f:
        for r in rows_for(names, (-1.0, 0.0), rng, 0.0005):
            f.write(json.dumps(r) + "\n")
    lines = shift.run(tmp_path / "out", sh, res)
    text = (tmp_path / "out" / "shift_decision.md").read_text(encoding="utf-8")
    assert "TRANSFER" in text.splitlines()[0] and "NO TRANSFER" not in text
    t = __import__("pandas").read_csv(tmp_path / "out" / "shift_contrasts.csv")
    assert len(t) == 17 and t.robust_n.max() == 3  # three pairs, not five directed shifts
    assert np.corrcoef(t.robust, t.pseudo_robust)[0, 1] > 0.9
    assert any("same sign" in l.lower() for l in lines)


def test_perm_spearman():
    from analysis.shift import perm_spearman
    x = np.arange(17.0)
    r, p = perm_spearman(x, x, n=2000)
    assert r == pytest.approx(1.0) and p < 0.001
    r, p = perm_spearman(x, -x, n=2000)
    assert p > 0.99
