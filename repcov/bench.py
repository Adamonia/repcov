"""Fair timing and energy benchmark (run AFTER the grid, alone, on an idle PC).

Usage:
  python -m repcov.bench --plan configs/bench_pc.yaml --out results/timing/timing_pc.jsonl --device cuda [--quick]

Fairness rules:
 1. One process runs all measurements one after the other. At the start, NVML must show a GPU
    utilisation below 10 % for 5 s. Otherwise the run waits (up to 10 min) and records a warning.
 2. The thread count is fixed for every model family: torch.set_num_threads(8). The OMP, MKL and
    OPENBLAS thread counts (8) are set by the .bat file.
 3. An untimed warm-up runs once per (dataset, family) before the timed repetitions (CUDA context,
    cuDNN autotune, first-touch allocations). The load time of a HF model is measured, but it is
    reported separately (model_load_s) and is not part of the train time.
 4. Train time runs from the raw training texts to a fitted model. It includes tokenisation,
    vectorisation, vocabulary and BPE training, and embedding computation (frozen models: the
    embeddings are computed fresh, the cache is off). It excludes disk loading, coverage metrics
    and corruption variants. The early-stopping rules are the same as in the grid, so the time
    reflects the real protocol. epochs_run and train_s_per_epoch are reported.
 5. Inference runs from raw test texts to labels on the same fixed test subset for every model
    (the first 2000 test documents after a fixed seeded shuffle, fewer if the test set is smaller),
    batch size 64 (sparse models: one matrix). Latency is measured with 200 single-document
    predictions (batch size 1): p50 and p95 in ms. These documents are the first 200 of the subset
    and are predicted after the batch pass.
 6. torch.cuda.synchronize() is called before every timestamp on CUDA.
 7. GPU energy is the difference of the NVML total-energy counter (mJ) between start and end of
    the train phase and of the inference phase. The GPU idle power is measured for 10 s at the
    start. The energy above idle is energy - idle_power x duration. CPU energy is not measured
    (Windows): the process CPU time (time.process_time) is reported instead. If NVML is missing
    (pip package nvidia-ml-py, import pynvml), the energy fields are null.
 8. The run order is randomised with a fixed seed (against thermal drift). GPU temperature and SM
    clock are recorded at the start and at the end of every run.
 9. Seeds 0, 1 and 2 are run. Every repetition is one row. The analysis takes medians.
10. macro_f1 (sanity check against the grid; computed on the test subset), n_params, peak VRAM
    (torch.cuda.max_memory_allocated) and peak RAM (process RSS, psutil) are recorded.
11. The run is resumable. A (dataset, config, seed) row that is already in the output file is
    skipped. Rows are appended atomically (as in run.py).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import __version__, pairing, run

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = run.MAX_LEN
SUBSET_SEED = 12345
ORDER_SEED = 20240601
FIELDS = [
    "dataset", "rep", "rep_family", "model", "handling", "heads", "bpe_vocab", "emb_init_std", "lr",
    "seed", "device", "n_train", "n_infer", "train_wall_s", "train_cpu_s", "train_gpu_energy_J",
    "train_gpu_energy_above_idle_J", "epochs_run", "train_s_per_epoch", "model_load_s",
    "infer_wall_s", "infer_docs_per_s", "infer_cpu_s", "infer_gpu_energy_J",
    "infer_gpu_energy_above_idle_J", "latency_ms_p50", "latency_ms_p95", "peak_vram_mb",
    "peak_ram_mb", "gpu_temp_start", "gpu_temp_end", "gpu_sm_clock_start", "gpu_sm_clock_end",
    "gpu_idle_power_W", "macro_f1", "n_params", "status", "error", "code_version", "timestamp",
    "warning"]


# ------------------------------------------------------------------ GPU (NVML)

class Gpu:
    """NVML wrapper. If NVML is missing, ok is False and every reading is None."""

    def __init__(self, index: int = 0):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.ok = True
        except Exception:
            pass

    def _get(self, fn):
        if not self.ok:
            return None
        try:
            return fn()
        except Exception:
            return None

    def energy_mJ(self):
        return self._get(lambda: self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h))

    def util(self):
        return self._get(lambda: self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu)

    def temp(self):
        return self._get(lambda: self.nv.nvmlDeviceGetTemperature(self.h, self.nv.NVML_TEMPERATURE_GPU))

    def sm_clock(self):
        return self._get(lambda: self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM))

    def power_W(self):
        mw = self._get(lambda: self.nv.nvmlDeviceGetPowerUsage(self.h))
        return None if mw is None else mw / 1000.0


class NullGpu(Gpu):
    """No GPU readings (CPU runs, or tests without NVML)."""

    def __init__(self):
        self.ok = False


def wait_for_idle(gpu: Gpu, window: float = 5.0, max_wait: float = 600.0, poll: float = 0.5,
                  thresh: float = 10.0) -> str:
    """Wait until GPU utilisation stays below thresh for `window` s. Return a warning text or ''."""
    if not gpu.ok:
        return "NVML not available: idle check skipped"
    start = time.time()
    quiet_since = None
    waited = False
    while True:
        u = gpu.util()
        now = time.time()
        if u is None:
            return "NVML utilisation not readable: idle check skipped"
        if u < thresh:
            quiet_since = quiet_since or now
            if now - quiet_since >= window:
                return f"GPU was busy at start, waited {now - start:.0f} s" if waited else ""
        else:
            quiet_since = None
            waited = True
        if now - start > max_wait:
            return f"GPU still busy after {max_wait:.0f} s (utilisation {u} %), measured anyway"
        time.sleep(poll)


def idle_power(gpu: Gpu, seconds: float = 10.0):
    """Mean GPU power (W) over `seconds`, from the energy counter (else from power samples)."""
    if not gpu.ok:
        return None
    e0, t0 = gpu.energy_mJ(), time.perf_counter()
    samples = []
    while time.perf_counter() - t0 < seconds:
        p = gpu.power_W()
        if p is not None:
            samples.append(p)
        time.sleep(min(0.25, max(0.01, seconds / 20)))
    e1, t1 = gpu.energy_mJ(), time.perf_counter()
    if e0 is not None and e1 is not None and t1 > t0:
        return (e1 - e0) / 1000.0 / (t1 - t0)
    return float(np.mean(samples)) if samples else None


# ------------------------------------------------------------------ measurement

def sync(device: str) -> None:
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def measure(fn, device: str, gpu: Gpu, idle_W):
    """Run fn() and return (result, wall_s, cpu_s, energy_J, energy_above_idle_J)."""
    sync(device)
    e0, c0, t0 = gpu.energy_mJ(), time.process_time(), time.perf_counter()
    res = fn()
    sync(device)
    t1, c1, e1 = time.perf_counter(), time.process_time(), gpu.energy_mJ()
    wall = t1 - t0
    if e0 is None or e1 is None:
        return res, wall, c1 - c0, None, None
    energy = (e1 - e0) / 1000.0
    above = None if idle_W is None else energy - idle_W * wall
    return res, wall, c1 - c0, energy, above


# ------------------------------------------------------------------ the model families
# Each family has a load stage (HF models only, timed separately) and a fit stage (timed).
# The fit stage returns a dict: predict(texts, batch_size) -> labels, n_params, epochs_run.

def load_stage(cfg, data, device):
    fam = run.family_of(cfg)
    if fam == "pretrained":
        from .models import load_hf_classifier
        model, tok = load_hf_classifier(cfg["rep"], data["n_classes"])
        return dict(model=model, tok=tok)
    if fam == "frozen":
        from .models import load_sentence_encoder
        return dict(enc=load_sentence_encoder(cfg["rep"], device))
    return {}


def fit_stage(cfg, data, state, device, seed, warm: bool):
    """From raw texts to a fitted model. warm=True: tiny untimed warm-up (1 epoch)."""
    from .models import (build_scratch, count_params, bpe_ids, embed_texts, fit_frozen_lr,
                         fit_sparse, train_bpe)
    from .textproc import word_tokenize
    from .train import fit_hf, fit_scratch, predict_hf, predict_scratch, prepare
    from .vocab import build_vocab, encode_all
    fam, nc = run.family_of(cfg), data["n_classes"]
    tr, y_tr = data["tr_texts"], data["y_tr"]
    dv, y_dv = data["dev_texts"], data["y_dev"]

    if fam == "sparse":
        fit = fit_sparse(cfg["rep"], tr, y_tr, dv, y_dv)
        return dict(predict=lambda texts, bs: fit["predict"](texts), n_params=fit["n_params"],
                    epochs_run=None)

    if fam == "scratch":
        h = cfg["handling"]
        tr_tok = [word_tokenize(t)[:MAX_LEN] for t in tr]
        dv_tok = [word_tokenize(t)[:MAX_LEN] for t in dv]
        te_tok = [word_tokenize(t)[:MAX_LEN] for t in data["test_texts"]] if h == "random_rows" else None
        vocab = build_vocab(h, tr_tok, dv_tok, te_tok, cfg["vocab_cap"])
        tr_ids, dv_ids = encode_all(vocab, tr_tok, MAX_LEN), encode_all(vocab, dv_tok, MAX_LEN)
        model = build_scratch(cfg["model"], vocab.n_rows, nc, subword=(h == "subword_compose"),
                              frozen_rows=vocab.frozen_rows, heads=cfg["heads"],
                              layers=cfg["layers"] or 2, emb_init_std=cfg["emb_init_std"],
                              max_len=MAX_LEN, seed=seed)
        epochs = 1 if warm else run.epochs_for(cfg["model"], len(tr))
        fit = fit_scratch(model, tr_ids, y_tr, dv_ids, y_dv, vocab=vocab, max_epochs=epochs,
                          device=device, seed=seed, lr=cfg["lr"], patience=run.PATIENCE)
        seen = [len(vocab.types)]

        def predict(texts, bs):
            ids = encode_all(vocab, [word_tokenize(t)[:MAX_LEN] for t in texts], MAX_LEN)
            if h == "subword_compose" and len(vocab.types) != seen[0]:
                seen[0] = len(vocab.types)
                prepare(model, vocab, device)  # refresh the hashed type tables
            return predict_scratch(model, ids, device, batch_size=bs)
        return dict(predict=predict, n_params=count_params(model), epochs_run=fit["epochs_run"])

    if fam == "bpe":
        tok = train_bpe(tr, cfg["bpe_vocab"])
        tr_ids, dv_ids = bpe_ids(tok, tr, MAX_LEN), bpe_ids(tok, dv, MAX_LEN)
        model = build_scratch(cfg["model"], tok.get_vocab_size() + 1, nc, heads=cfg["heads"],
                              layers=cfg["layers"] or 2, emb_init_std=cfg["emb_init_std"],
                              max_len=MAX_LEN, seed=seed)
        epochs = 1 if warm else run.epochs_for(cfg["model"], len(tr))
        fit = fit_scratch(model, tr_ids, y_tr, dv_ids, y_dv, max_epochs=epochs, device=device,
                          seed=seed, lr=cfg["lr"], patience=run.PATIENCE)
        return dict(predict=lambda texts, bs: predict_scratch(model, bpe_ids(tok, texts, MAX_LEN),
                                                              device, batch_size=bs),
                    n_params=count_params(model), epochs_run=fit["epochs_run"])

    if fam == "pretrained":
        model, tok = state["model"], state["tok"]
        fit = fit_hf(model, tok, tr, y_tr, dv, y_dv, device=device, seed=seed, max_len=MAX_LEN,
                     batch_size=run.FT_BATCH, max_epochs=1 if warm else run.FT_MAX_EPOCHS,
                     patience=run.FT_PATIENCE)
        return dict(predict=lambda texts, bs: predict_hf(model, tok, texts, device, batch_size=bs,
                                                         max_len=MAX_LEN),
                    n_params=fit["n_params"], epochs_run=fit["epochs_run"])

    # frozen embeddings + LR: embeddings are computed fresh (no cache)
    enc = state["enc"]
    prefix = pairing.prefix_for(run.load_registry(), cfg["rep"])
    emb = lambda texts, bs=64: embed_texts(enc, [prefix + t for t in texts], batch_size=bs,
                                           max_len=MAX_LEN)
    clf, _, _ = fit_frozen_lr(emb(tr), y_tr, emb(dv), y_dv)
    n_enc = sum(p.numel() for p in enc.parameters())
    return dict(predict=lambda texts, bs: clf.predict(emb(texts, bs)),
                n_params=int(n_enc + clf.coef_.size + clf.intercept_.size), epochs_run=None)


# ------------------------------------------------------------------ plan, order, rows

def test_subset(n_test: int, n_infer: int) -> np.ndarray:
    """Indices of the fixed test subset (seeded shuffle, first n_infer)."""
    return np.random.RandomState(SUBSET_SEED).permutation(n_test)[:n_infer]


def config_name(c: dict) -> str:
    return "|".join(str(c.get(k)) for k in ("rep", "model", "handling", "heads", "bpe_vocab",
                                            "emb_init_std", "lr"))


def row_key(dataset: str, c: dict, seed: int) -> str:
    return f"{dataset}|{config_name(c)}|{seed}"


def make_tasks(plan: dict, datasets, quick: bool = False) -> list:
    """(dataset, normalized config, seed) in a fixed random order."""
    seeds = plan.get("seeds", [0, 1, 2])
    cfgs = plan["configs"]
    if quick:
        names = plan.get("quick_configs") or [c.get("name") for c in cfgs[:3]]
        cfgs = [c for c in cfgs if c.get("name") in names]
        seeds = seeds[:1]
        datasets = datasets[:1]
    frac = plan.get("train_frac", 1.0)
    tasks = []
    for d in datasets:
        for c in cfgs:
            raw = {k: v for k, v in c.items() if k != "name"}
            norm = run.normalize({**raw, "dataset": d, "train_frac": frac, "seed": 0})
            for s in seeds:
                tasks.append((d, norm, s))
    random.Random(ORDER_SEED).shuffle(tasks)
    return tasks


def done_rows(path: Path) -> set:
    keys = set()
    if path.is_file():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                keys.add(f"{r['dataset']}|{r['rep']}|{r['model']}|{r['handling']}|{r['heads']}|"
                         f"{r['bpe_vocab']}|{r['emb_init_std']}|{r['lr']}|{r['seed']}")
    return keys


def key_of_row_fields(dataset, c, seed) -> str:
    return (f"{dataset}|{c['rep']}|{c['model']}|{run.handling_label(c)}|{c['heads']}|"
            f"{c['bpe_vocab']}|{c['emb_init_std']}|{c['lr']}|{seed}")


def load_data(name, plan, root):
    """Raw texts of train (fraction), dev and the fixed test subset."""
    ctx = run.load_ctx(name, root)
    n_test = len(ctx["texts"]["test"])
    sub = test_subset(n_test, plan.get("infer_docs", 2000))
    return dict(ctx=ctx, n_classes=ctx["n_classes"], sub=sub,
                dev_texts=ctx["texts"]["dev"], y_dev=ctx["y"]["dev"],
                test_texts=ctx["texts"]["test"],
                sub_texts=[ctx["texts"]["test"][i] for i in sub], y_sub=ctx["y"]["test"][sub])


def train_split(data, frac, seed, limit=None):
    ctx = data["ctx"]
    from .data import stratified_indices
    y = ctx["y"]["train"]
    if limit:
        frac = min(1.0, limit / len(y))
    idx = stratified_indices(y, frac, seed)
    return dict(data, tr_texts=[ctx["texts"]["train"][i] for i in idx], y_tr=y[idx])


def empty_row(dataset, c, seed, device):
    row = {k: None for k in FIELDS}
    row.update(dataset=dataset, rep=c["rep"], rep_family=run.family_of(c), model=c["model"],
               handling=run.handling_label(c), heads=c["heads"], bpe_vocab=c["bpe_vocab"],
               emb_init_std=c["emb_init_std"], lr=c["lr"], seed=seed, device=device,
               code_version=__version__)
    return row


def bench_one(dataset, c, seed, data, device, gpu, idle_W, plan):
    """One timed repetition. Returns a row dict."""
    import torch
    from .models import macro_f1
    from .train import set_seed, track_memory
    cuda = device == "cuda"
    row = empty_row(dataset, c, seed, device)
    d = train_split(data, c["train_frac"], seed)
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    row.update(gpu_temp_start=gpu.temp(), gpu_sm_clock_start=gpu.sm_clock(), gpu_idle_power_W=idle_W,
               n_train=len(d["tr_texts"]), n_infer=len(d["sub_texts"]))
    sync(device)
    t0 = time.perf_counter()
    state = load_stage(c, d, device)
    sync(device)
    row["model_load_s"] = time.perf_counter() - t0 if state else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    with track_memory("cpu") as ram:
        fitted, wall, cpu, e, above = measure(lambda: fit_stage(c, d, state, device, seed, False),
                                              device, gpu, idle_W)
        row.update(train_wall_s=wall, train_cpu_s=cpu, train_gpu_energy_J=e,
                   train_gpu_energy_above_idle_J=above, epochs_run=fitted["epochs_run"],
                   n_params=fitted["n_params"])
        if fitted["epochs_run"]:
            row["train_s_per_epoch"] = wall / fitted["epochs_run"]
        predict = fitted["predict"]
        texts = d["sub_texts"]
        preds, wall, cpu, e, above = measure(lambda: predict(texts, 64), device, gpu, idle_W)
        row.update(infer_wall_s=wall, infer_docs_per_s=len(texts) / wall if wall > 0 else None,
                   infer_cpu_s=cpu, infer_gpu_energy_J=e, infer_gpu_energy_above_idle_J=above,
                   macro_f1=macro_f1(d["y_sub"], preds))
        lat = []
        for t in texts[: plan.get("latency_docs", 200)]:
            sync(device)
            t1 = time.perf_counter()
            predict([t], 1)
            sync(device)
            lat.append((time.perf_counter() - t1) * 1000.0)
        if lat:
            row.update(latency_ms_p50=float(np.percentile(lat, 50)),
                       latency_ms_p95=float(np.percentile(lat, 95)))
    row["peak_ram_mb"] = ram["peak_mem_mb"]
    row["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None
    row.update(gpu_temp_end=gpu.temp(), gpu_sm_clock_end=gpu.sm_clock(), status="ok",
               timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    del fitted, state
    return row


def warm_up(c, data, device, seed):
    """Untimed warm-up: tiny train (1 epoch) and one prediction batch."""
    d = train_split(data, 1.0, seed, limit=256)
    d = dict(d, dev_texts=d["dev_texts"][:64], y_dev=d["y_dev"][:64])
    state = load_stage(c, d, device)
    fitted = fit_stage(c, d, state, device, seed, True)
    fitted["predict"](d["sub_texts"][:64], 64)
    sync(device)


def run_bench(plan: dict, out_path, device: str = "cpu", datasets=None, quick: bool = False,
              root=None, gpu: Gpu | None = None, idle_check_s: float = 5.0, idle_power_s: float = 10.0,
              log=print) -> tuple[int, int]:
    import torch
    from .data import dataset_available, data_root
    torch.set_num_threads(int(plan.get("threads", 8)))
    gpu = gpu if gpu is not None else (Gpu() if device == "cuda" else NullGpu())
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = datasets or plan["datasets"]
    avail = [n for n in names if dataset_available(n, root)]
    for n in names:
        if n not in avail:
            log(f"WARNING: dataset '{n}' is missing in {data_root(root)}. It is skipped.")
    tasks = make_tasks(plan, avail, quick)
    done = done_rows(out_path)
    todo = [t for t in tasks if key_of_row_fields(*t) not in done]
    log(f"{len(tasks)} repetitions planned, {len(todo)} to do, device={device}")
    if not todo:
        return 0, 0
    warning = wait_for_idle(gpu, idle_check_s) if gpu.ok else ("NVML not available: energy fields are null"
                                                              if device == "cuda" else "")
    idle_W = idle_power(gpu, idle_power_s)
    log(f"idle GPU power: {idle_W} W. {warning}")
    cache, warmed = {}, set()
    n_ok = n_err = 0
    t_start = time.time()
    for i, (dataset, c, seed) in enumerate(todo):
        row = empty_row(dataset, c, seed, device)
        try:
            if dataset not in cache:
                cache[dataset] = load_data(dataset, plan, root)
            fam = (dataset, run.family_of(c))
            if fam not in warmed:
                warm_up(c, cache[dataset], device, seed)
                warmed.add(fam)
            row = bench_one(dataset, c, seed, cache[dataset], device, gpu, idle_W, plan)
            row["warning"] = warning or None
            n_ok += 1
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}"[:500],
                       timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       warning=warning or None)
            n_err += 1
            log(f"ERROR {dataset} {c['rep']} {c['model']} seed {seed}: {exc}")
        run.append_rows(out_path, [row])
        log(f"[{i + 1}/{len(todo)}] {dataset} {c['rep']} {c['model']} {c['handling'] or ''} seed {seed} "
            f"{row['status']} train {row['train_wall_s'] and round(row['train_wall_s'], 1)} s | "
            f"elapsed {run.fmt_time(time.time() - t_start)}")
    return n_ok, n_err


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fair timing and energy benchmark.")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--quick", action="store_true", help="1 dataset, 1 repetition, few configs")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--idle-check-seconds", type=float, default=5.0)
    ap.add_argument("--idle-power-seconds", type=float, default=10.0)
    a = ap.parse_args(argv)
    plan = yaml.safe_load(Path(a.plan).read_text(encoding="utf-8"))
    ds = a.datasets.split(",") if a.datasets else None
    n_ok, n_err = run_bench(plan, a.out, a.device, ds, a.quick, a.data_root,
                            idle_check_s=a.idle_check_seconds, idle_power_s=a.idle_power_seconds)
    return 1 if (n_ok == 0 and n_err > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
