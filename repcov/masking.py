"""Deletion and masking control, and the natural shift test (PROTOCOL item 12).

Two questions: does the loss of fine-tuned encoders on unseen words come from the lost words or from the
inserted ones? And does a mask on unseen words give the quality back, without training?

Experiment "corrupt": the runs of the real-word control (one run per cell, full training set). The seeded
sample of repcov.mechanism (at most N_DOCS test documents) is scored in nine conditions. A condition is a
version of the test text and a mask:

  version  clean     the original test text
           pseudo    the words at the I3 positions are replaced with pseudo-words (I3, rho = 0.2)
           real      the same positions are replaced with real out-of-domain words (I3R)
           delete    the words at the same positions are deleted
  mask     none      no mask
           inserted  the inserted words are masked (oracle: their positions are known)
           unseen    every word that does not occur in the training texts is masked (no oracle)

Experiment "shift": all polemo2_in runs on the full training set are scored on the in-domain test set
(clean) and on the out-of-domain test set of KLEJ PolEmo 2.0-OUT (out), without and with the unseen mask.
The training set of PolEmo 2.0-OUT is the training set of PolEmo 2.0-IN (data_prep/polemo2_out.py checks it).

A mask removes the units of a word from the input of the model:
  - fine-tuned and frozen encoders: attention mask 0 on the pieces of the word (positions do not change);
  - BPE models: the pieces of the word are dropped;
  - sparse models: the word is deleted from the text.
A word is a whitespace token. It is unseen when one of its word units with a letter
(textproc.word_tokenize) does not occur in the training texts. Punctuation and numbers are never masked.

No model is trained again, except the sparse models and the logistic regression on frozen embeddings
(from the cached train and dev embeddings), as in the real-word control.
Output: results/masking.jsonl, one row per (run, condition). Resumable: done runs are skipped.

Usage: python -m repcov.masking --experiment corrupt [--families pretrained bpe] [--limit N] [--list]
       python -m repcov.masking --experiment shift
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .textproc import pseudo_word, word_set, word_tokenize

RHO = 0.2
N_DOCS = 2000        # the sample of repcov.mechanism
BATCH = 32
SHIFT_SOURCE = "polemo2_in"
SHIFT_TARGET = "polemo2_out"
CORRUPT = ["clean|none", "clean|unseen", "pseudo|none", "pseudo|inserted", "pseudo|unseen",
           "real|none", "real|inserted", "real|unseen", "delete|none"]
SHIFT = ["clean|none", "clean|unseen", "out|none", "out|unseen"]
DEFAULT_FAMILIES = {"corrupt": ["pretrained", "bpe"], "shift": ["pretrained", "frozen", "bpe", "sparse"]}
ORDER = {"pretrained": 0, "bpe": 1, "frozen": 2, "sparse": 3}
HAS_LETTER = re.compile(r"[^\W\d_]")


# ------------------------------------------------------------------ text versions and masks

def _positions(n_words: int, rho: float, rng: random.Random) -> list[int]:
    """The I3 positions, drawn as in textproc.corrupt_text (same calls on the same stream)."""
    k = min(int(rho * n_words + rng.random()), n_words)
    return rng.sample(range(n_words), k)


def _join(toks: list[str], pos) -> tuple[str, list[tuple[int, int]]]:
    """Join the tokens with one space. Return the text and the character spans of the tokens at pos."""
    ps, spans, at = set(pos), [], 0
    for i, t in enumerate(toks):
        if i in ps:
            spans.append((at, at + len(t)))
        at += len(t) + 1
    return " ".join(toks), spans


def corrupt_pseudo(text: str, rho: float, seed: int, doc_id: str, forbidden: set):
    """The text of textproc.corrupt_text, and the spans of the new words."""
    toks = text.split()
    if rho <= 0 or not toks:
        return text, []
    rng = random.Random(f"repcov-I3|{seed}|{doc_id}")
    pos = _positions(len(toks), rho, rng)
    for i in pos:
        toks[i] = pseudo_word(rng, forbidden)
    return _join(toks, pos)


def corrupt_real(text: str, rho: float, seed: int, doc_id: str, words: list[str]):
    """The text of realword.corrupt_text_real, and the spans of the new words."""
    toks = text.split()
    if rho <= 0 or not toks or not words:
        return text, []
    rng = random.Random(f"repcov-I3|{seed}|{doc_id}")
    pos = _positions(len(toks), rho, rng)
    pick = random.Random(f"repcov-I3R|{seed}|{doc_id}")
    for i in pos:
        toks[i] = pick.choice(words)
    return _join(toks, pos)


def delete_words(text: str, rho: float, seed: int, doc_id: str) -> str:
    """The text without the words at the I3 positions."""
    toks = text.split()
    if rho <= 0 or not toks:
        return text
    pos = set(_positions(len(toks), rho, random.Random(f"repcov-I3|{seed}|{doc_id}")))
    return " ".join(t for i, t in enumerate(toks) if i not in pos)


def train_units(texts) -> set[str]:
    """All word units (textproc.word_tokenize) of the training texts."""
    out = set()
    for t in texts:
        out.update(word_tokenize(t))
    return out


def unseen_spans(text: str, units: set[str]) -> list[tuple[int, int]]:
    """Spans of the whitespace tokens with a word unit that has a letter and is not in units."""
    out = []
    for m in re.finditer(r"\S+", text):
        if any(HAS_LETTER.search(u) and u not in units for u in word_tokenize(m.group())):
            out.append(m.span())
    return out


def drop_spans(text: str, spans) -> str:
    """The text without the spans (sparse models: a masked word is deleted)."""
    if not spans:
        return text
    parts, at = [], 0
    for a, b in sorted(spans):
        parts.append(text[at:a])
        at = b
    parts.append(text[at:])
    return " ".join("".join(parts).split())


def overlaps(a0: int, a1: int, spans) -> bool:
    return a1 > a0 and any(a0 < e and a1 > b for b, e in spans)


def hits(offsets, spans) -> np.ndarray:
    """For each (start, end) offset: does it overlap a span? Empty offsets never do."""
    o = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    if not len(spans) or not len(o):
        return np.zeros(len(o), dtype=bool)
    sp = np.asarray(spans, dtype=np.int64)
    return (o[:, 1] > o[:, 0]) & ((o[:, :1] < sp[None, :, 1]) & (o[:, 1:] > sp[None, :, 0])).any(1)


def corrupt_conditions(docs, seed, forbidden, words, units) -> dict:
    """{condition: [(text, masked spans), ...]}, in the order of docs. No real-word conditions without words."""
    names = [c for c in CORRUPT if words or not c.startswith("real")]
    out = {c: [] for c in names}
    for d in docs:
        t, i = d["text"], d["id"]
        out["clean|none"].append((t, []))
        out["clean|unseen"].append((t, unseen_spans(t, units)))
        pt, ps = corrupt_pseudo(t, RHO, seed, i, forbidden)
        out["pseudo|none"].append((pt, []))
        out["pseudo|inserted"].append((pt, ps))
        out["pseudo|unseen"].append((pt, unseen_spans(pt, units)))
        if words:
            rt, rs = corrupt_real(t, RHO, seed, i, words)
            out["real|none"].append((rt, []))
            out["real|inserted"].append((rt, rs))
            out["real|unseen"].append((rt, unseen_spans(rt, units)))
        out["delete|none"].append((delete_words(t, RHO, seed, i), []))
    return out


def shift_conditions(in_docs, out_docs, units) -> dict:
    return {"clean|none": [(d["text"], []) for d in in_docs],
            "clean|unseen": [(d["text"], unseen_spans(d["text"], units)) for d in in_docs],
            "out|none": [(d["text"], []) for d in out_docs],
            "out|unseen": [(d["text"], unseen_spans(d["text"], units)) for d in out_docs]}


# ------------------------------------------------------------------ scorers
# A scorer has predict(rows) -> (predictions, masked share). rows: [(text, masked spans), ...].
# Masked share: mean over the documents of masked units / units of the text.

def _mask_batch(offs, attention, rows, idx, shift=0):
    """Set the attention mask to 0 on the pieces that overlap a masked span. Return the masked shares."""
    shares = []
    for r, i in enumerate(idx):
        spans = [(a + shift, b + shift) for a, b in rows[i][1]]
        content = (attention[r] == 1) & (offs[r][:, 1] > offs[r][:, 0])  # special tokens have empty offsets
        drop = content & hits(offs[r], spans)
        attention[r][drop] = 0
        shares.append(drop.sum() / max(int(content.sum()), 1))
    return shares


class FineTuned:
    def __init__(self, src, ctx, device, max_len):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = src["weights_path"]
        self.tok = AutoTokenizer.from_pretrained(path, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
        self.device, self.max_len = device, max_len

    def predict(self, rows):
        import torch
        order = np.argsort([len(t) for t, _ in rows], kind="stable")
        pred, share = np.zeros(len(rows), dtype=np.int64), np.zeros(len(rows))
        with torch.no_grad():
            for s in range(0, len(order), BATCH):
                idx = order[s:s + BATCH]
                enc = self.tok([rows[i][0] for i in idx], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt", return_offsets_mapping=True)
                offs = enc.pop("offset_mapping").numpy()
                att = enc["attention_mask"].numpy().copy()
                share[idx] = _mask_batch(offs, att, rows, idx)
                enc["attention_mask"] = torch.from_numpy(att)
                enc = enc.to(self.device)
                with torch.autocast("cuda", enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits
                pred[idx] = logits.argmax(1).cpu().numpy()
        return pred, float(share.mean()) if len(share) else 0.0


class Frozen:
    """Sentence encoder + logistic regression. The regression is fitted again on the cached train embeddings."""

    def __init__(self, src, ctx, device, max_len):
        from . import embcache, pairing, run
        from .models import embed_texts, fit_frozen_lr, load_sentence_encoder
        cfg = json.loads(src["config_json"])
        mid = cfg["rep"]
        self.prefix = pairing.prefix_for(run.load_registry(), mid)
        self.enc = load_sentence_encoder(mid, device)
        self.enc.max_seq_length = max_len
        self.device = device

        def get(split):
            texts = ctx["texts"][split]
            fn = lambda: embed_texts(self.enc, [self.prefix + t for t in texts], max_len=max_len)  # noqa: E731
            return embcache.load_or_embed(ctx["name"], mid, split, 0.0, cfg["seed"], len(texts), fn)[0]

        self.clf, _, _ = fit_frozen_lr(get("train"), ctx["y"]["train"], get("dev"), ctx["y"]["dev"])

    def predict(self, rows):
        import torch
        import torch.nn.functional as F
        enc, shift = self.enc, len(self.prefix)
        texts = [self.prefix + t for t, _ in rows]
        lower = bool(getattr(enc[0], "do_lower_case", False))
        order = np.argsort([len(t) for t in texts], kind="stable")
        out, share = [None] * len(rows), np.zeros(len(rows))
        with torch.no_grad():
            for s in range(0, len(order), BATCH):
                idx = order[s:s + BATCH]
                batch = [texts[i] for i in idx]
                feats = enc.tokenize(batch)
                ref = enc.tokenizer([t.lower() if lower else t for t in batch], padding=True,
                                    truncation="longest_first", max_length=enc.max_seq_length,
                                    return_offsets_mapping=True, return_tensors="pt")
                if not torch.equal(ref["input_ids"], feats["input_ids"].cpu()):
                    raise RuntimeError("the offsets do not match the tokenisation of the sentence encoder")
                att = feats["attention_mask"].cpu().numpy().copy()
                share[idx] = _mask_batch(ref["offset_mapping"].numpy(), att, rows, idx, shift)
                feats["attention_mask"] = torch.from_numpy(att)
                feats = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in feats.items()}
                emb = F.normalize(enc(feats)["sentence_embedding"].float(), dim=-1).cpu().numpy()
                for r, i in enumerate(idx):
                    out[i] = emb[r]
        return self.clf.predict(np.stack(out)), float(share.mean()) if len(share) else 0.0


class Bpe:
    """Byte-level BPE model trained from scratch (pool or Transformer), from its saved folder."""

    def __init__(self, src, ctx, device, max_len):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from .models import build_scratch
        from .train import prepare
        path = Path(src["weights_path"])
        info = json.loads((path / "run.json").read_text(encoding="utf-8"))
        arch, cfg = info["arch"], info["config"]
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        model = build_scratch(arch["model"], arch["n_rows"], arch["n_classes"], heads=arch.get("heads"),
                              layers=arch.get("layers") or 2, emb_init_std=arch.get("emb_init_std") or 1.0,
                              max_len=arch.get("max_len") or max_len, seed=cfg["seed"])
        sd = load_file(str(path / "model.safetensors"))
        ref = model.state_dict()
        model.load_state_dict({n: v.to(ref[n].dtype) for n, v in sd.items()}, strict=True)
        prepare(model, None, device)
        self.model, self.device, self.max_len = model, device, arch.get("max_len") or max_len

    def predict(self, rows):
        from .train import predict_scratch
        ids, share = [], []
        for e, (_, spans) in zip(self.tok.encode_batch([t for t, _ in rows]), rows):
            drop = hits(e.offsets, spans)
            keep = [i + 1 for i, d in zip(e.ids, drop) if not d]
            share.append(float(drop.mean()) if len(drop) else 0.0)
            ids.append(keep[:self.max_len])
        return predict_scratch(self.model, ids, self.device), float(np.mean(share)) if share else 0.0


class Sparse:
    """TF-IDF or counts model, fitted again (it has no saved weights). A masked word is deleted."""

    def __init__(self, src, ctx, device, max_len):
        from .models import fit_sparse
        cfg = json.loads(src["config_json"])
        fit = fit_sparse(cfg["rep"], ctx["texts"]["train"], ctx["y"]["train"],
                         ctx["texts"]["dev"], ctx["y"]["dev"])
        self.predict_texts = fit["predict"]

    def predict(self, rows):
        texts, share = [], []
        for t, spans in rows:
            n = len(t.split())
            texts.append(drop_spans(t, spans))
            share.append(len(spans) / n if n else 0.0)
        return np.asarray(self.predict_texts(texts)), float(np.mean(share)) if share else 0.0


SCORERS = {"pretrained": FineTuned, "frozen": Frozen, "bpe": Bpe, "sparse": Sparse}


# ------------------------------------------------------------------ runs

def select_runs(results: Path, experiment: str, families, datasets=None) -> list[dict]:
    """corrupt: the runs of the real-word control (full training set, one run per cell).
    shift: all polemo2_in runs on the full training set."""
    from .rescore import per_cell, source_runs
    if experiment == "shift":
        datasets = [SHIFT_SOURCE]
    rows = source_runs(results, tuple(families), datasets)
    rows = [r for r in rows if r.get("train_frac") == 1.0 and r.get("vocab_cap") is None]
    if experiment == "corrupt":
        rows = per_cell(rows, 1)
    return sorted(rows, key=lambda r: (ORDER.get(r["rep_family"], 9), r["dataset"], r["run_key"]))


def done_runs(out: Path, experiment: str) -> set:
    keys = set()
    if out.is_file():
        for line in open(out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("experiment") == experiment and r.get("status") == "ok":
                keys.add(r["source_run_key"])
    return keys


def sample(ctx) -> list[int]:
    """The seeded test sample of repcov.mechanism."""
    n = len(ctx["ds"]["test"])
    return sorted(random.Random(f"mechanism|{ctx['name']}").sample(range(n), min(n, N_DOCS)))


def real_words(dataset: str) -> list[str]:
    from .realword import lexicon
    try:
        return [w for w, _, _ in lexicon(dataset)["words"]]
    except Exception as exc:  # no donor dataset: the real-word conditions are skipped
        print(f"WARNING: no real-word lexicon for {dataset}: {exc}", flush=True)
        return []


def out_docs(ctx, root=None):
    """The out-of-domain test set and its labels, with the label ids of the source dataset."""
    from .data import load_dataset
    docs = load_dataset(SHIFT_TARGET, root)["test"]
    l2i = {lab: i for i, lab in enumerate(ctx["labels"])}
    unknown = {d["label"] for d in docs} - set(l2i)
    if unknown:
        raise ValueError(f"{SHIFT_TARGET} has labels that {ctx['name']} does not have: {sorted(unknown)}")
    return docs, np.array([l2i[d["label"]] for d in docs])


def score_run(src, ctx, experiment, device, cache) -> list[dict]:
    from . import run
    from .models import macro_f1
    cfg = json.loads(src["config_json"])
    seed = cfg["seed"]
    units = cache.get(("units", ctx["name"]))
    if units is None:
        units = cache[("units", ctx["name"])] = train_units(ctx["texts"]["train"])
    if experiment == "corrupt":
        idx = sample(ctx)
        key = (ctx["name"], seed)
        if cache.get("conds", (None,))[0] != key:  # runs of the same dataset and seed share the texts
            docs = [ctx["ds"]["test"][j] for j in idx]
            forbidden = cache.get(("forbidden", ctx["name"]))
            if forbidden is None:
                forbidden = word_set(t for s in ("train", "dev", "test") for t in ctx["texts"][s])
                cache[("forbidden", ctx["name"])] = forbidden
            words = cache.get(("words", ctx["name"]))
            if words is None:
                words = cache[("words", ctx["name"])] = real_words(ctx["name"])
            cache["conds"] = (key, corrupt_conditions(docs, seed, forbidden, words, units))
        conds = cache["conds"][1]
        ys = {c: ctx["y"]["test"][idx] for c in conds}
        base = {c: "clean|none" for c in conds}
        n_test = len(ctx["ds"]["test"])
    else:
        odocs, oy = cache.get("out") or out_docs(ctx)
        cache["out"] = (odocs, oy)
        conds = shift_conditions(ctx["ds"]["test"], odocs, units)
        ys = {c: (ctx["y"]["test"] if c.startswith("clean") else oy) for c in conds}
        base = {c: c.split("|")[0] + "|none" for c in conds}
        n_test = None
    scorer = SCORERS[src["rep_family"]](src, ctx, device, run.MAX_LEN)
    preds, lines = {}, []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for c, rows in conds.items():
        p, share = scorer.predict(rows)
        preds[c] = p
        y = ys[c]
        version, mask = c.split("|")
        lines.append(dict(
            experiment=experiment, source_run_key=src["run_key"], dataset=cfg["dataset"],
            family=src["rep_family"], rep=cfg["rep"], model=cfg["model"], handling=src.get("handling"),
            emb_init_std=cfg.get("emb_init_std"), heads=cfg.get("heads"), bpe_vocab=cfg.get("bpe_vocab"),
            seed=seed, condition=c, version=version, mask=mask, n_docs=len(rows),
            n_test=n_test if n_test is not None else len(rows),
            macro_f1=macro_f1(y, p), accuracy=float(np.mean(np.asarray(p) == y)),
            flip_rate=float(np.mean(p != preds[base[c]])) if base[c] in preds else 0.0,
            masked_share=share, source_macro_f1=src.get("macro_f1"), status="ok", error=None,
            code_version=run.__version__, timestamp=now))
    del scorer
    return lines


def error_line(src, experiment, exc) -> dict:
    cfg = json.loads(src["config_json"])
    return dict(experiment=experiment, source_run_key=src["run_key"], dataset=cfg["dataset"],
                family=src["rep_family"], rep=cfg["rep"], model=cfg["model"], condition=None,
                status="error", error=f"{type(exc).__name__}: {exc}"[:500],
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", choices=("corrupt", "shift"), required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/masking.jsonl")
    ap.add_argument("--families", nargs="*", default=None,
                    help="default: pretrained bpe (corrupt); pretrained frozen bpe sparse (shift)")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="stop after N runs (a test)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--list", action="store_true", help="only print the counts")
    a = ap.parse_args(argv)
    families = a.families or DEFAULT_FAMILIES[a.experiment]
    bad = set(families) - set(SCORERS)
    if bad:
        ap.error(f"unknown families: {sorted(bad)}")
    rows = select_runs(Path(a.results), a.experiment, families, a.datasets)
    out = Path(a.out)
    done = done_runs(out, a.experiment)
    todo = [r for r in rows if r["run_key"] not in done]
    counts = {}
    for r in todo:
        counts[r["rep_family"]] = counts.get(r["rep_family"], 0) + 1
    print(f"{a.experiment}: {len(rows)} runs, {len(rows) - len(todo)} done, {len(todo)} to do: {counts}", flush=True)
    if a.list or not todo:
        return 0
    if a.limit:
        todo = todo[:a.limit]
    from . import run
    from .train import pick_device, setup_threads
    device = pick_device(a.device)
    setup_threads(device)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx, cache, t_start, n_err = None, {}, time.time(), 0
    for i, src in enumerate(todo):
        t0 = time.time()
        name = json.loads(src["config_json"])["dataset"]
        try:
            if ctx is None or ctx["name"] != name:
                ctx = run.load_ctx(name)
                cache = {k: v for k, v in cache.items() if k == "out"}
            lines, status = score_run(src, ctx, a.experiment, device, cache), "ok"
        except Exception as exc:  # record and go on
            lines, status, n_err = [error_line(src, a.experiment, exc)], "error", n_err + 1
            print(f"ERROR {src['run_key'][:8]} {name} {src['rep']}: {exc}", flush=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(line, ensure_ascii=False, default=str) + "\n" for line in lines))
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        el = time.time() - t_start
        eta = el / (i + 1) * (len(todo) - i - 1)
        print(f"[{i + 1}/{len(todo)}] {status} {name} {src['rep_family']} {src['rep']} "
              f"took {time.time() - t0:.0f}s | ETA {run.fmt_time(eta)}", flush=True)
    print(f"Finished: {len(todo) - n_err} ok, {n_err} errors.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
