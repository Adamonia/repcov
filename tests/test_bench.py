import json
import sys
import time

import numpy as np
import pytest
import yaml

from repcov import bench, run


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(run, "MIN_STEPS", 1)
    monkeypatch.setattr(run, "FT_MAX_EPOCHS", 2)


def plan(tiny=None):
    cfgs = [
        {"name": "sp", "rep": "tfidf_word", "model": "lr"},
        {"name": "nb", "rep": "counts_word", "model": "nb"},
        {"name": "pool", "rep": "word", "model": "pool", "handling": "zero", "emb_init_std": 0.02},
        {"name": "cnn", "rep": "word", "model": "cnn", "handling": "zero", "emb_init_std": 0.02},
        {"name": "bpe", "rep": "bpe", "model": "transformer", "heads": 2, "bpe_vocab": 1000},
        {"name": "sub", "rep": "word_subword", "model": "pool"},
    ]
    if tiny:
        cfgs += [{"name": "ft", "rep": str(tiny), "model": "finetune"},
                 {"name": "fz", "rep": str(tiny), "model": "frozen_lr"}]
    return {"datasets": ["toy", "absent"], "seeds": [0, 1], "threads": 2, "train_frac": 1.0,
            "infer_docs": 30, "latency_docs": 5, "quick_configs": ["sp", "pool"], "configs": cfgs}


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


class FakeGpu(bench.Gpu):
    """Counter that grows with time: 100 W."""

    def __init__(self):
        self.ok = True
        self.t0 = time.perf_counter()

    def energy_mJ(self):
        return int((time.perf_counter() - self.t0) * 100_000)

    def util(self):
        return 0

    def temp(self):
        return 55

    def sm_clock(self):
        return 2100

    def power_W(self):
        return 100.0


def test_bench_rows_resume_and_null_energy(toy_root, tmp_path):
    out = tmp_path / "t.jsonl"
    t0 = time.time()
    res = bench.run_bench(plan(), out, "cpu", root=toy_root, log=lambda m: None, idle_power_s=0.2)
    assert res == (12, 0)  # 6 configs x 2 seeds; the missing dataset is skipped
    r = rows(out)
    assert len(r) == 12 and all(x["status"] == "ok" and set(x) == set(bench.FIELDS) for x in r)
    for x in r:
        assert x["train_wall_s"] > 0 and x["infer_docs_per_s"] > 0 and x["n_infer"] == 30
        assert x["latency_ms_p50"] > 0 and x["latency_ms_p95"] >= x["latency_ms_p50"]
        assert x["train_gpu_energy_J"] is None and x["infer_gpu_energy_J"] is None  # no NVML
        assert x["train_cpu_s"] >= 0 and x["peak_ram_mb"] and 0 <= x["macro_f1"] <= 1 and x["n_params"] > 0
        assert x["peak_vram_mb"] is None and x["code_version"]
    by = {x["model"] + str(x["heads"]): x for x in r if x["seed"] == 0}
    assert by["lrNone"]["epochs_run"] is None and by["poolNone"]["epochs_run"] >= 1
    assert by["poolNone"]["train_s_per_epoch"] == pytest.approx(by["poolNone"]["train_wall_s"] / by["poolNone"]["epochs_run"])
    # resume: nothing runs again
    assert bench.run_bench(plan(), out, "cpu", root=toy_root, log=lambda m: None, idle_power_s=0.2) == (0, 0)
    assert len(rows(out)) == 12
    assert time.time() - t0 < 300


def test_order_subset_and_quick(toy_root):
    p = plan()
    a = [(d, bench.config_name(c), s) for d, c, s in bench.make_tasks(p, ["toy"])]
    b = [(d, bench.config_name(c), s) for d, c, s in bench.make_tasks(p, ["toy"])]
    assert a == b and a != sorted(a)  # fixed seed, but shuffled
    q = bench.make_tasks(p, ["toy", "other"], quick=True)
    assert len(q) == 2 and {t[0] for t in q} == {"toy"} and {t[2] for t in q} == {0}
    s1, s2 = bench.test_subset(100, 30), bench.test_subset(100, 30)
    assert (s1 == s2).all() and len(set(s1)) == 30
    assert len(bench.test_subset(10, 30)) == 10
    d = bench.load_data("toy", p, toy_root)
    assert len(d["sub_texts"]) == 30 and len(d["y_sub"]) == 30


def test_energy_with_fake_gpu_and_idle_wait(toy_root, tmp_path):
    out = tmp_path / "g.jsonl"
    p = plan()
    p["configs"] = p["configs"][:1]
    p["seeds"] = [0]
    res = bench.run_bench(p, out, "cpu", root=toy_root, gpu=FakeGpu(), log=lambda m: None,
                          idle_check_s=0.2, idle_power_s=0.3)
    assert res == (1, 0)
    x = rows(out)[0]
    assert x["gpu_idle_power_W"] == pytest.approx(100, rel=0.2)
    assert x["train_gpu_energy_J"] == pytest.approx(100 * x["train_wall_s"], rel=0.3)
    assert abs(x["train_gpu_energy_above_idle_J"]) < 0.3 * x["train_gpu_energy_J"] + 0.05
    assert x["gpu_temp_start"] == 55 and x["gpu_sm_clock_end"] == 2100
    # busy GPU: the wait ends with a warning
    class Busy(FakeGpu):
        def util(self):
            return 90
    w = bench.wait_for_idle(Busy(), window=0.1, max_wait=0.3, poll=0.05)
    assert "still busy" in w
    assert bench.wait_for_idle(FakeGpu(), window=0.1, max_wait=1, poll=0.05) == ""


def test_nvml_missing_is_not_fatal(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    g = bench.Gpu()
    assert not g.ok and g.energy_mJ() is None and g.temp() is None
    assert bench.idle_power(g, 0.1) is None


def test_quick_cli_and_bad_run_gives_error_row(toy_root, tmp_path):
    p = tmp_path / "plan.yaml"
    pl = plan()
    pl["datasets"] = ["toy"]
    p.write_text(yaml.safe_dump(pl), encoding="utf-8")
    out = tmp_path / "q.jsonl"
    code = bench.main(["--plan", str(p), "--out", str(out), "--device", "cpu", "--quick",
                       "--data-root", str(toy_root), "--idle-power-seconds", "0.1"])
    assert code == 0 and len(rows(out)) == 2
    pl["configs"] = [{"name": "bad", "rep": "no/such-model", "model": "finetune"}]
    p.write_text(yaml.safe_dump(pl), encoding="utf-8")
    out2 = tmp_path / "e.jsonl"
    code = bench.main(["--plan", str(p), "--out", str(out2), "--device", "cpu",
                       "--data-root", str(toy_root), "--idle-power-seconds", "0.1"])
    assert code == 1 and rows(out2)[0]["status"] == "error"


def test_hf_families(toy_root, tmp_path, tiny_dir):
    from sentence_transformers import SentenceTransformer, models
    st = tmp_path / "st"
    w = models.Transformer(str(tiny_dir), max_seq_length=64)
    SentenceTransformer(modules=[w, models.Pooling(w.get_embedding_dimension(), "mean")]).save(str(st))
    pl = plan()
    pl["datasets"] = ["toy"]
    pl["seeds"] = [0]
    pl["configs"] = [{"name": "ft", "rep": str(tiny_dir), "model": "finetune"},
                     {"name": "fz", "rep": str(st), "model": "frozen_lr"}]
    out = tmp_path / "h.jsonl"
    assert bench.run_bench(pl, out, "cpu", root=toy_root, log=lambda m: None, idle_power_s=0.1) == (2, 0)
    r = {x["model"]: x for x in rows(out)}
    assert r["finetune"]["model_load_s"] > 0 and r["finetune"]["epochs_run"] >= 1
    assert r["frozen_lr"]["model_load_s"] > 0 and r["frozen_lr"]["epochs_run"] is None
    assert r["finetune"]["n_params"] > 0 and r["frozen_lr"]["latency_ms_p50"] > 0
