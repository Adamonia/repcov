import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

from repcov import launch, run

ROOT = Path(run.__file__).resolve().parents[1]


def make_plan(tmp_path, toy_root, devices=("cpu", "cpu")):
    grid = {
        "defaults": {"datasets": ["toy"], "corruption": [0.0, 0.2], "train_frac": 1.0, "seed": 0,
                     "emb_init_std": 1.0},
        "blocks": [
            {"name": "S", "phase": 1, "variants": [{"rep": "tfidf_word", "model": "lr"},
                                                    {"rep": "counts_word", "model": "nb"}]},
            {"name": "P", "phase": 1, "rep": "word", "model": "pool", "handling": ["zero", "random_rows"]},
            {"name": "P2", "phase": 2, "rep": "word", "model": "pool", "handling": "unk_trained"},
        ]}
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump(grid), encoding="utf-8")
    streams = [
        {"name": "sp", "blocks": ["S"], "device": devices[0], "env": {"REPCOV_THREADS": "1"}},
        {"name": "nn", "blocks": ["P", "P2"], "device": devices[1], "env": {"REPCOV_THREADS": "1"}},
    ]
    for s in streams:
        s.update(out=str(tmp_path / f"{s['name']}.jsonl"), log=str(tmp_path / "logs" / f"{s['name']}.log"),
                 data_root=str(toy_root))
    plan_file = tmp_path / "plan.yaml"
    plan_file.write_text(yaml.safe_dump({"grid": str(tmp_path / "grid.yaml"), "streams": streams}),
                         encoding="utf-8")
    return launch.load_plan(plan_file)


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def test_launch_status_and_resume(toy_root, tmp_path):
    plan = make_plan(tmp_path, toy_root)
    st0 = [launch.stream_status(plan, s) for s in plan["streams"]]
    assert [(x["done"], x["total"]) for x in st0] == [(0, 2), (0, 3)]
    msgs = []
    t0 = time.time()
    assert launch.launch(plan, every=1.0, poll=0.2, log=msgs.append, quiet=0) == 0
    assert time.time() - t0 < 50
    assert [launch.stream_status(plan, s)["done"] for s in plan["streams"]] == [2, 3]
    assert len(rows(tmp_path / "sp.jsonl")) == 4 and len(rows(tmp_path / "nn.jsonl")) == 6
    assert all(r["status"] == "ok" for r in rows(tmp_path / "nn.jsonl"))
    assert any("3/3 runs done" in m for m in msgs)
    assert (tmp_path / "logs" / "nn.log").is_file()
    # restart: everything is done, no new rows
    assert launch.launch(plan, every=1.0, poll=0.2, log=lambda m: None, quiet=0) == 0
    assert len(rows(tmp_path / "nn.jsonl")) == 6
    assert launch.main(["--plan", str(tmp_path / "plan.yaml"), "--status"]) == 0


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a box without CUDA")
def test_failed_stream_gives_nonzero(toy_root, tmp_path):
    plan = make_plan(tmp_path, toy_root, devices=("cpu", "cuda"))
    assert launch.launch(plan, every=60, poll=0.2, log=lambda m: None, quiet=0) == 1
    assert len(rows(tmp_path / "sp.jsonl")) == 4  # the other stream still finished


def test_stop_all_and_plan_checks(tmp_path, toy_root):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    launch.stop_all({"x": p}, wait=5)
    assert p.poll() is not None
    plan = make_plan(tmp_path, toy_root)
    plan["streams"][1]["blocks"] = ["S"]
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump({"grid": str(tmp_path / "grid.yaml"),
                                                       "streams": plan["streams"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        launch.load_plan(tmp_path / "bad.yaml")


def test_plan_list_and_real_plan(toy_root, tmp_path, capsys):
    timing = yaml.safe_load((ROOT / "configs" / "run_times.yaml").read_text())
    plan = make_plan(tmp_path, toy_root)
    out = launch.print_plan_list(plan, timing, toy_root)
    assert out[1] > 0 and out["total"] >= out[1]
    real = launch.load_plan(ROOT / "configs" / "grid_streams.yaml")  # block names exist in grid.yaml
    assert [s["name"] for s in real["streams"]] == ["gpu_pretrained", "gpu_scratch", "cpu_sparse"]
    grid_blocks = {b["name"] for b in real["_grid"]["blocks"]}
    assert grid_blocks == {b for s in real["streams"] for b in s["blocks"]}  # every block is planned


def test_other_grid_running(toy_root, tmp_path):
    plan = make_plan(tmp_path, toy_root)
    assert launch.other_grid_running(plan, quiet=5, max_wait=0, log=lambda m: None) is False  # no logs yet
    log = Path(plan["streams"][0]["log"])
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("x", encoding="utf-8")
    assert launch.other_grid_running(plan, quiet=60, max_wait=0, log=lambda m: None) is True
    t0 = time.time()
    assert launch.other_grid_running(plan, quiet=1.5, max_wait=10, log=lambda m: None) is False
    assert time.time() - t0 < 5


def test_launch_restarts_stream_after_max_hours(toy_root, tmp_path):
    """A stream with max_hours stops after each run here; the launcher starts it again until all runs are done."""
    plan = make_plan(tmp_path, toy_root)
    for s in plan["streams"]:
        s["max_hours"] = 1e-9
    msgs = []
    assert launch.launch(plan, every=60, poll=0.2, log=msgs.append, quiet=0, min_age=0) == 0
    st = {s["name"]: launch.stream_status(plan, s) for s in plan["streams"]}
    assert all(v["done"] == v["total"] for v in st.values())
    assert any("restarted stream" in m for m in msgs)
