"""Why do fine-tuned encoders lose quality on unseen words? (article Section 5.9)

For each saved fine-tuned encoder (the runs of the real-word control), the test text is scored in five
versions with the same corrupted positions (rho = 0.2, the positions of I3):

  clean       the original text;
  pseudo      pseudo-words (I3);
  real        real out-of-domain words (I3R);
  real_whole  only real words that the tokeniser keeps as ONE piece (words the encoder knows as a unit);
  real_split  only real words that the tokeniser cuts into THREE or more pieces.

Per version: macro-F1, the share of predictions that change against the clean text, the cosine distance
between the clean and the corrupted final-layer [CLS] vectors, and the attention of [CLS] in the last
layer on the pieces of the inserted words (mean over heads), also divided by the share of these pieces.

At most N_DOCS test documents are used (a seeded sample), the same for every version.
Output: results/mechanism.jsonl, one row per (run, version).

Usage: python -m repcov.mechanism --results results --out results/mechanism.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

RHO = 0.2
N_DOCS = 2000
BATCH = 32
MIN_WORDS = 50  # a word subset with fewer words is skipped


def positions(text: str, rho: float, seed: int, doc_id: str) -> list[int]:
    """The word positions that I3 and I3R replace (same random stream as textproc.corrupt_text)."""
    toks = text.split()
    if rho <= 0 or not toks:
        return []
    rng = random.Random(f"repcov-I3|{seed}|{doc_id}")
    k = min(int(rho * len(toks) + rng.random()), len(toks))
    return sorted(rng.sample(range(len(toks)), k))


def replace(text: str, pos: list[int], new: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Put new words at pos. Return the text and the character spans of the new words."""
    toks = text.split()
    for p, w in zip(pos, new):
        toks[p] = w
    spans, at, out = [], 0, []
    ps = set(pos)
    for i, t in enumerate(toks):
        if i in ps:
            spans.append((at, at + len(t)))
        out.append(t)
        at += len(t) + 1
    return " ".join(out), spans


def n_pieces(tok, word: str) -> int:
    return len(tok(" " + word, add_special_tokens=False)["input_ids"])


def versions(docs, seed, tok, words, pseudo_texts):
    """{name: [(text, spans), ...]} for the five versions. None for a word subset that is too small."""
    whole = [w for w in words if n_pieces(tok, w) == 1]
    split = [w for w in words if n_pieces(tok, w) >= 3]
    out = {"clean": [(d["text"], []) for d in docs]}
    subsets = dict(real=words, real_whole=whole, real_split=split)
    for name in ("pseudo", "real", "real_whole", "real_split"):
        if name != "pseudo" and len(subsets[name]) < MIN_WORDS:
            out[name] = None
            continue
        rows = []
        for d, pt in zip(docs, pseudo_texts):
            pos = positions(d["text"], RHO, seed, d["id"])
            if name == "pseudo":
                new = [pt.split()[p] for p in pos]
            else:
                pick = random.Random(f"repcov-I3R|{seed}|{d['id']}")
                new = [pick.choice(subsets[name]) for _ in pos]
            rows.append(replace(d["text"], pos, new))
        out[name] = rows
    return out, dict(n_whole=len(whole), n_split=len(split), n_words=len(words))


def score_version(model, tok, rows, device, max_len):
    """Predictions, final-layer [CLS] vectors and the [CLS] attention share on the inserted pieces."""
    import torch
    preds, cls, att, share = [], [], [], []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(rows), BATCH):
            chunk = rows[s:s + BATCH]
            enc = tok([t for t, _ in chunk], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt", return_offsets_mapping=True)
            offs = enc.pop("offset_mapping").numpy()
            enc = enc.to(device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                out = model(**enc, output_hidden_states=True, output_attentions=True)
            preds.append(out.logits.argmax(1).cpu().numpy())
            cls.append(out.hidden_states[-1][:, 0].float().cpu().numpy())
            a = out.attentions[-1][:, :, 0, :].float().mean(1).cpu().numpy()  # [batch, keys]
            mask = enc["attention_mask"].cpu().numpy().astype(bool)
            for i, (_, spans) in enumerate(chunk):
                ins = np.zeros(mask.shape[1], dtype=bool)
                for j, (a0, a1) in enumerate(offs[i]):
                    if a1 > a0 and mask[i, j] and any(a0 < e and a1 > b for b, e in spans):
                        ins[j] = True
                real = mask[i] & ~((offs[i][:, 0] == 0) & (offs[i][:, 1] == 0))  # no special tokens
                att.append(float(a[i][ins].sum()))
                share.append(float(ins.sum() / max(real.sum(), 1)))
    return np.concatenate(preds), np.concatenate(cls), np.array(att), np.array(share)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/mechanism.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    from .rescore import per_cell, source_runs
    rows = source_runs(Path(a.results), ("pretrained",))
    rows = per_cell([r for r in rows if r.get("train_frac") == 1.0], 1)
    out = Path(a.out)
    done = set()
    if out.is_file():
        done = {json.loads(l)["source_run_key"] for l in open(out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["run_key"] not in done]
    print(f"{len(rows)} fine-tuned runs, {len(done)} done, {len(todo)} to do", flush=True)
    if a.limit:
        todo = todo[:a.limit]
    import torch
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from . import run
    from .realword import lexicon
    from .train import pick_device
    device = pick_device(a.device)
    ctx = None
    for i, src in enumerate(todo):
        t0 = time.time()
        cfg = json.loads(src["config_json"])
        if ctx is None or ctx["name"] != cfg["dataset"]:
            ctx = run.load_ctx(cfg["dataset"])
            words = [w for w, _, _ in lexicon(cfg["dataset"])["words"]]
        seed = cfg["seed"]
        n = len(ctx["ds"]["test"])
        idx = sorted(random.Random(f"mechanism|{cfg['dataset']}").sample(range(n), min(n, N_DOCS)))
        docs = [ctx["ds"]["test"][j] for j in idx]
        pseudo = [run.test_texts(ctx, RHO, seed)[j] for j in idx]
        y = ctx["y"]["test"][idx]
        path = src["weights_path"]
        tok = AutoTokenizer.from_pretrained(path, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, attn_implementation="eager").float().to(device)
        vers, info = versions(docs, seed, tok, words, pseudo)
        base = None
        lines = []
        for name, vrows in vers.items():
            if vrows is None:
                continue
            p, c, att, share = score_version(model, tok, vrows, device, run.MAX_LEN)
            if base is None:
                base = (p, c)
            cos = 1 - (c * base[1]).sum(1) / (np.linalg.norm(c, axis=1) * np.linalg.norm(base[1], axis=1) + 1e-12)
            ok = share > 0
            lines.append(dict(
                source_run_key=src["run_key"], dataset=cfg["dataset"], rep=cfg["rep"], seed=seed,
                version=name, n_docs=len(idx), macro_f1=float(f1_score(y, p, average="macro")),
                flip_rate=float((p != base[0]).mean()), cls_cos_dist=float(cos.mean()),
                att_inserted=float(att[ok].mean()) if ok.any() else None,
                piece_share=float(share[ok].mean()) if ok.any() else None,
                att_ratio=float((att[ok] / share[ok]).mean()) if ok.any() else None, **info))
        with open(out, "a", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{i + 1}/{len(todo)}] {cfg['dataset']} {cfg['rep']} took {time.time() - t0:.0f}s "
              f"(whole {info['n_whole']}, split {info['n_split']} words)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
