"""Training and prediction for scratch torch models and HF fine-tuning."""
from __future__ import annotations

import os
import random
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import macro_f1, count_params

MIN_LEN = 5  # the CNN needs at least the widest filter width


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return name


def setup_threads(device: str) -> None:
    if device == "cpu":
        torch.set_num_threads(int(os.environ.get("REPCOV_THREADS", 0)) or os.cpu_count() or 1)


@contextmanager
def track_memory(device: str):
    """Yield a dict. Key peak_mem_mb is set on exit (GPU allocator peak, or sampled process RSS)."""
    out = {"peak_mem_mb": None}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        try:
            yield out
        finally:
            out["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        return
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        yield out
        return
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            stop.wait(0.2)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        yield out
    finally:
        stop.set()
        th.join()
        peak[0] = max(peak[0], proc.memory_info().rss)
        out["peak_mem_mb"] = peak[0] / 2 ** 20


def collate(ids_list, index, min_len: int = MIN_LEN) -> torch.Tensor:
    """Pad the selected id lists with 0 to the longest one (at least min_len)."""
    n = max(min_len, max((len(ids_list[i]) for i in index), default=0))
    x = np.zeros((len(index), n), dtype=np.int64)
    for r, i in enumerate(index):
        ids = ids_list[i]
        x[r, : len(ids)] = ids
    return torch.from_numpy(x)


def param_groups(model: nn.Module, wd: float = 0.01) -> list[dict]:
    """No weight decay on embedding matrices. Weight decay wd on all other weights."""
    emb_ids = {id(p) for m in model.modules()
               if isinstance(m, (nn.Embedding, nn.EmbeddingBag)) for p in m.parameters()}
    emb = [p for p in model.parameters() if id(p) in emb_ids]
    rest = [p for p in model.parameters() if id(p) not in emb_ids]
    return [dict(params=emb, weight_decay=0.0), dict(params=rest, weight_decay=wd)]


def prepare(model: nn.Module, vocab, device: str) -> None:
    """Move the model and refresh the subword type tables (if any)."""
    model.to(device)
    if vocab is not None and hasattr(model.emb, "set_types"):
        model.emb.set_types(vocab)


@torch.no_grad()
def predict_scratch(model: nn.Module, ids_list, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval()
    order = np.argsort([len(x) for x in ids_list], kind="stable")
    preds = np.zeros(len(ids_list), dtype=np.int64)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        logits = model(collate(ids_list, idx).to(device))
        preds[idx] = logits.argmax(dim=1).cpu().numpy()
    return preds


def fit_scratch(model: nn.Module, train_ids, y_train, dev_ids, y_dev, *, vocab=None,
                max_epochs: int, device: str, seed: int, lr: float = 1e-3,
                batch_size: int = 64, patience: int = 2, wd: float = 0.01) -> dict:
    """AdamW, early stopping on dev macro-F1, best epoch kept.

    Returns best_epoch, epochs_run, train_time_s, best_dev_f1, peak_mem_mb.
    """
    set_seed(seed)
    prepare(model, vocab, device)
    opt = torch.optim.AdamW(param_groups(model, wd), lr=lr)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    y = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    n = len(train_ids)
    best = dict(f1=-1.0, epoch=0, state=None)
    bad = 0
    epochs_run = 0
    with track_memory(device) as mem:
        t0 = time.perf_counter()
        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = np.random.RandomState(seed * 1000 + epoch).permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                x = collate(train_ids, idx).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = nn.functional.cross_entropy(model(x).float(), y[idx].to(device))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            epochs_run = epoch
            f1 = macro_f1(y_dev, predict_scratch(model, dev_ids, device))
            if f1 > best["f1"]:
                best = dict(f1=f1, epoch=epoch,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        train_time = time.perf_counter() - t0
    model.load_state_dict(best["state"])
    return dict(best_epoch=best["epoch"], epochs_run=epochs_run, train_time_s=train_time,
                best_dev_f1=best["f1"], peak_mem_mb=mem["peak_mem_mb"])


# ---------------------------------------------------------------- HF fine-tuning (P1)

@torch.no_grad()
def predict_hf(model, tok, texts, device: str, batch_size: int = 64, max_len: int = 256) -> np.ndarray:
    model.eval()
    texts = list(texts)
    order = np.argsort([len(t) for t in texts], kind="stable")
    preds = np.zeros(len(texts), dtype=np.int64)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt").to(device)
        preds[idx] = model(**enc).logits.argmax(dim=1).cpu().numpy()
    return preds


def checkpoint_dir() -> Path:
    """Folder of the epoch checkpoints: REPCOV_CKPT, default %LOCALAPPDATA%\\repcov\\checkpoints (outside OneDrive)."""
    r = os.environ.get("REPCOV_CKPT")
    if r:
        return Path(r)
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "repcov" / "checkpoints" if base else Path.home() / ".repcov" / "checkpoints"


CKPT_MIN_FREE_GB = 10


def _save_checkpoint(path: Path, state: dict) -> None:
    """Write the checkpoint to a temporary file, then rename it: a crash never leaves a half-written file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < CKPT_MIN_FREE_GB * 1e9:
            print(f"[checkpoint] not saved: less than {CKPT_MIN_FREE_GB} GB free on {path.parent}", flush=True)
            return
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
    except Exception as exc:  # a checkpoint is a help, not a must
        print(f"[checkpoint] not saved: {exc!r}", flush=True)


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[checkpoint] cannot read {path}, training starts again: {exc!r}", flush=True)
        return None


def fit_hf(model, tok, train_texts, y_train, dev_texts, y_dev, *, device: str, seed: int,
           lr: float = 2e-5, batch_size: int = 32, max_epochs: int = 3, patience: int = 2,
           max_len: int = 256, checkpoint: Path | None = None) -> dict:
    """Fine-tune a HF sequence classifier. fp16 autocast on CUDA only.

    checkpoint: file for the state after each epoch (model, optimizer, schedule, best model, random state).
    If the file exists, training continues after its last epoch, so a stop or a crash loses at most one
    epoch. The caller deletes the file when the run is done."""
    from transformers import get_linear_schedule_with_warmup
    set_seed(seed)
    model.to(device)
    train_texts = list(train_texts)
    y = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    n = len(train_texts)
    steps = max_epochs * ((n + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = dict(f1=-1.0, epoch=0, state=None)
    bad = 0
    epochs_run = 0
    time_before = 0.0  # training time of the epochs in the checkpoint
    finished = False
    resumed_from = 0
    ck = _load_checkpoint(Path(checkpoint)) if checkpoint is not None and Path(checkpoint).is_file() else None
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        best, bad, epochs_run, time_before, finished = ck["best"], ck["bad"], ck["epoch"], ck["time"], ck["finished"]
        resumed_from = epochs_run
        torch.set_rng_state(ck["rng_cpu"])
        if ck.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        print(f"[checkpoint] training continues after epoch {epochs_run}", flush=True)
    with track_memory(device) as mem:
        t0 = time.perf_counter()
        for epoch in range(epochs_run + 1, max_epochs + 1):
            if finished:
                break
            model.train()
            perm = np.random.RandomState(seed * 1000 + epoch).permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                enc = tok([train_texts[i] for i in idx], truncation=True, max_length=max_len,
                          padding=True, return_tensors="pt").to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(**enc).logits
                loss = nn.functional.cross_entropy(logits.float(), y[idx].to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale_before:  # the optimizer step ran (not skipped)
                    sched.step()
            epochs_run = epoch
            f1 = macro_f1(y_dev, predict_hf(model, tok, dev_texts, device, max_len=max_len))
            if f1 > best["f1"]:
                best = dict(f1=f1, epoch=epoch,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                bad = 0
            else:
                bad += 1
            finished = bad >= patience or epoch == max_epochs
            if checkpoint is not None:
                _save_checkpoint(Path(checkpoint), dict(
                    model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict(), best=best, bad=bad, epoch=epoch, finished=finished,
                    time=time_before + time.perf_counter() - t0, rng_cpu=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
            if finished:
                break
        train_time = time_before + time.perf_counter() - t0
    model.load_state_dict(best["state"])
    return dict(best_epoch=best["epoch"], epochs_run=epochs_run, train_time_s=train_time,
                best_dev_f1=best["f1"], peak_mem_mb=mem["peak_mem_mb"],
                n_params=count_params(model), resumed_from_epoch=resumed_from)
