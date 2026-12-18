"""Stop and resume: epoch checkpoints of fine-tuning, the run lock and the stop after repeated errors."""
import json

import pytest

from repcov import run


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def _fit(tiny_dir, toy_root, checkpoint=None, epochs=3):
    torch = pytest.importorskip("torch")
    from repcov import train
    from repcov.data import label_index, load_dataset
    from repcov.models import load_hf_classifier
    ds = load_dataset("toy", toy_root)
    l2i = label_index(ds)
    tr, dv = ds["train"][:40], ds["dev"]
    torch.manual_seed(0)
    model, tok = load_hf_classifier(str(tiny_dir), 3)
    fit = train.fit_hf(model, tok, [d["text"] for d in tr], [l2i[d["label"]] for d in tr],
                       [d["text"] for d in dv], [l2i[d["label"]] for d in dv], device="cpu", seed=0,
                       lr=1e-3, batch_size=8, max_epochs=epochs, patience=10, max_len=32, checkpoint=checkpoint)
    return fit, {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_finetune_resumes_after_a_crash(toy_root, tiny_dir, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from repcov import train
    ref_fit, ref = _fit(tiny_dir, toy_root)
    ck = tmp_path / "run.pt"
    save = train._save_checkpoint

    def crash_after_first(path, state):
        save(path, state)
        raise KeyboardInterrupt  # the stop or crash comes right after epoch 1 is saved
    monkeypatch.setattr(train, "_save_checkpoint", crash_after_first)
    with pytest.raises(KeyboardInterrupt):
        _fit(tiny_dir, toy_root, checkpoint=ck)
    monkeypatch.setattr(train, "_save_checkpoint", save)
    assert ck.is_file() and not ck.with_suffix(".tmp").exists()
    fit, got = _fit(tiny_dir, toy_root, checkpoint=ck)
    assert fit["resumed_from_epoch"] == 1 and fit["epochs_run"] == 3
    assert fit["best_epoch"] == ref_fit["best_epoch"] and fit["best_dev_f1"] == pytest.approx(ref_fit["best_dev_f1"])
    for k in ref:
        assert torch.allclose(ref[k].float(), got[k].float(), atol=1e-5), k
    fit2, _ = _fit(tiny_dir, toy_root, checkpoint=ck)  # a finished checkpoint: no more training
    assert fit2["resumed_from_epoch"] == 3 and fit2["epochs_run"] == 3


def test_checkpoint_deleted_after_rows_written(toy_root, tiny_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("REPCOV_CKPT", str(tmp_path / "ck"))
    monkeypatch.setenv("REPCOV_SAVE_WEIGHTS", "0")
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0], "train_frac": 0.5, "seed": 0},
         "blocks": [{"name": "P1", "rep": str(tiny_dir), "model": "finetune"}]}
    out = tmp_path / "ft.jsonl"
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)
    assert read(out)[0]["status"] == "ok"
    assert list((tmp_path / "ck").glob("*")) == []


def test_second_runner_on_the_same_file_is_refused(toy_root, tmp_path):
    out = tmp_path / "o.jsonl"
    held = run.lock_file(out.with_name(out.name + ".lock"))
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0], "train_frac": 1.0, "seed": 0},
         "blocks": [{"name": "S1", "rep": "tfidf_word", "model": "lr"}]}
    with pytest.raises(RuntimeError, match="another run"):
        run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None)
    held.close()
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=lambda m: None) == (1, 0)


def test_stop_after_errors_in_a_row(toy_root, tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("CUDA error: unspecified launch failure")
    monkeypatch.setattr(run, "execute", broken)
    g = {"defaults": {"datasets": ["toy"], "corruption": [0.0], "train_frac": 1.0, "seed": [0, 1, 2, 3]},
         "blocks": [{"name": "E1", "rep": "word", "model": "pool", "handling": ["zero", "random_rows"]}]}
    msgs = []
    out = tmp_path / "o.jsonl"
    assert run.run_grid(g, out, root=toy_root, device="cpu", log=msgs.append) == (0, run.MAX_ERRORS_IN_A_ROW)
    assert any("in a row" in m for m in msgs)
    monkeypatch.undo()
    assert run.run_grid(g, out, root=toy_root, device="cpu", retry_errors=True, log=lambda m: None) == (8, 0)
