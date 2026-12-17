"""Weight-space kill test (PROTOCOL item 13): do the saved weights tell which seed of a configuration is
more robust to pseudo-words, beyond its clean score?

  features  one row of weight statistics per saved model            -> results/zoo_features.csv
  analyse   prediction of the robustness on a fresh pseudo-word draw -> analysis/out/zoo_decision.md

The label is the loss on a fresh draw (repcov.rescore --kind fresh): clean macro-F1 minus macro-F1 at
rho = 0.2. Only the differences between seeds of the same configuration are predicted (labels, features
and baselines are centred per configuration), so the weights cannot win by recognising the dataset or
the architecture. The test is leave-one-dataset-out.

Usage: python -m repcov.zoo features --results results [--families scratch] [--limit N]
       python -m repcov.zoo analyse --results results --out analysis/out
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

QS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
ROLES = ("emb", "hidden", "out")
SAMPLE = 20_000  # values sampled per tensor for the pooled statistics
CFG_COLS = ("dataset", "rep_family", "rep", "model", "handling", "train_frac", "vocab_cap", "emb_init_std",
            "bpe_vocab", "heads", "layers")
# Decision rule, fixed before the run (PROTOCOL item 13 c).
GO_RHO = 0.2
ALPHA = 0.05


# ------------------------------------------------------------------ features

def role(name: str, shape) -> str:
    n = name.lower()
    if len(shape) == 2 and ("emb" in n or "bucket" in n):
        return "emb"
    if n.startswith("fc.") or "classifier" in n:
        return "out"
    return "hidden"


def _stats(prefix: str, x: np.ndarray) -> dict:
    sd = float(x.std())
    f = {f"{prefix}_log_n": float(np.log10(x.size)), f"{prefix}_mean": float(x.mean()), f"{prefix}_std": sd,
         f"{prefix}_absmean": float(np.abs(x).mean()),
         f"{prefix}_kurt": float(((x - x.mean()) ** 4).mean() / sd ** 4) if sd > 0 else 0.0,
         f"{prefix}_small": float((np.abs(x) < 1e-4).mean())}
    for q, v in zip(QS, np.quantile(x, QS)):
        f[f"{prefix}_q{int(q * 100):02d}"] = float(v)
    return f


def model_features(path: Path) -> dict:
    """Statistics of the weights of one saved model, pooled by role (embedding, hidden, output)."""
    from safetensors.numpy import load_file
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors file in {path}")
    rng = np.random.default_rng(0)
    pools = {r: [] for r in ROLES}
    total = {r: 0 for r in ROLES}
    feats = {}
    for f in files:
        for name, t in load_file(str(f)).items():
            if t.dtype.kind != "f" or t.size == 0:
                continue
            r = role(name, t.shape)
            total[r] += t.size
            x = t.astype(np.float32, copy=False)
            if r == "emb" and "emb_rownorm_mean" not in feats:  # the largest embedding table comes first
                norms = np.linalg.norm(x, axis=1)
                feats.update(emb_rownorm_mean=float(norms.mean()), emb_rownorm_std=float(norms.std()),
                             emb_rownorm_q05=float(np.quantile(norms, 0.05)),
                             emb_rownorm_q50=float(np.quantile(norms, 0.5)),
                             emb_rownorm_q95=float(np.quantile(norms, 0.95)),
                             emb_zero_rows=float((norms == 0).mean()))
            if r == "out" and x.ndim == 2:
                s = np.linalg.svd(x, compute_uv=False)
                feats.update(out_sv_top=float(s[0]), out_sv_ratio=float(s[0] / max(np.sqrt((s ** 2).sum()), 1e-12)))
            flat = x.ravel()
            pools[r].append(flat if flat.size <= SAMPLE else flat[rng.choice(flat.size, SAMPLE, replace=False)])
    for r in ROLES:
        if pools[r]:
            feats.update(_stats(r, np.concatenate(pools[r])))
            feats[f"{r}_log_n"] = float(np.log10(total[r]))
    return feats


def inventory(results: Path) -> list[dict]:
    with open(results / "weights_inventory.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("exists", "1") == "1"]


def features(results: Path, limit=0, families=None) -> int:
    out = results / "zoo_features.csv"
    done = set()
    if out.is_file():
        with open(out, encoding="utf-8") as f:
            done = {r["run_key"] for r in csv.DictReader(f)}
    todo = [r for r in inventory(results) if r["run_key"] not in done
            and (not families or r.get("rep_family") in families)]
    if limit:
        todo = todo[:limit]
    print(f"features: {len(done)} done, {len(todo)} to do", flush=True)
    rows, t0 = [], time.time()
    for i, r in enumerate(todo):
        try:
            rows.append(dict(run_key=r["run_key"], **model_features(Path(r["weights_path"]))))
        except Exception as exc:  # record and go on
            print(f"ERROR {r['run_key'][:8]} {r['dataset']} {r['model']}: {exc}", flush=True)
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"[{i + 1}/{len(todo)}] ok features {r['dataset']} | ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.1f}min",
                  flush=True)
    if rows:
        import pandas as pd
        new = pd.DataFrame(rows)
        if out.is_file():
            new = pd.concat([pd.read_csv(out), new], ignore_index=True)
        new.to_csv(out, index=False)
    print(f"Finished: {len(rows)} ok, {len(todo) - len(rows)} errors.", flush=True)
    return 0


# ------------------------------------------------------------------ analysis

def load_table(results: Path):
    """One row per saved model: configuration, clean and dev macro-F1, losses on the old and fresh draw,
    and the weight features."""
    import pandas as pd
    grid = []
    for name in ("runs_pc_gpu_scratch.jsonl", "runs_pc_gpu_pretrained.jsonl"):
        p = results / name
        if p.is_file():
            grid.append(pd.read_json(p, lines=True))
    g = pd.concat(grid)
    g = g[g.status == "ok"]
    clean = g[g.corruption == 0].drop_duplicates("run_key").set_index("run_key")
    old = g[g.corruption == 0.2].drop_duplicates("run_key").set_index("run_key").macro_f1
    fr = pd.read_json(results / "runs_fresh.jsonl", lines=True)
    fr = fr[(fr.status == "ok") & (fr.corruption == 0.2)].drop_duplicates("source_run_key").set_index("source_run_key")
    feats = pd.read_csv(results / "zoo_features.csv").set_index("run_key")
    t = clean[list(CFG_COLS) + ["macro_f1", "dev_macro_f1", "seed"]].rename(columns={"macro_f1": "f0", "dev_macro_f1": "dev"})
    t["loss_old"] = t.f0 - old
    t["loss"] = t.f0 - fr.macro_f1
    t = t.join(feats, how="inner").dropna(subset=["loss", "loss_old"])
    t["cfg"] = ["|".join(map(str, row)) for row in t[list(CFG_COLS)].itertuples(index=False)]
    return t, list(feats.columns)


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def loo_dataset(x: np.ndarray, y: np.ndarray, ds: np.ndarray) -> dict:
    """Ridge regression trained on the other datasets; Spearman of prediction and label per held-out
    dataset."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = {}
    for d in np.unique(ds):
        tr, te = ds != d, ds == d
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(x[tr], y[tr])
        out[d] = _spearman(m.predict(x[te]), y[te])
    return out


def analyse(results: Path, out_dir: Path) -> list[str]:
    import pandas as pd
    from scipy.stats import wilcoxon
    t, fcols = load_table(results)
    size = t.groupby("cfg").cfg.transform("size")
    t = t[size >= 2].copy()
    cols = fcols + ["f0", "dev", "loss", "loss_old"]
    t[cols] = t[cols].fillna(0.0)
    c = t[cols] - t.groupby("cfg")[cols].transform("mean")  # differences between seeds of one configuration
    keep = [f for f in fcols if c[f].std() > 0]
    y, ds = c.loss.values, t.dataset.values
    sets = {"weights": keep, "clean F1": ["f0"], "clean + dev F1": ["f0", "dev"],
            "weights + clean + dev F1": keep + ["f0", "dev"]}
    res = {k: loo_dataset(c[v].values, y, ds) for k, v in sets.items()}
    ceiling = {d: _spearman(c.loss_old.values[ds == d], y[ds == d]) for d in np.unique(ds)}
    tab = pd.DataFrame(res).assign(**{"old draw (reference)": pd.Series(ceiling)})
    tab.index.name = "dataset"

    def p_pos(v):
        v = np.asarray(v)
        return float(wilcoxon(v, alternative="greater").pvalue) if np.any(v != 0) else 1.0

    def p_gain(a, b):
        d = np.asarray(a) - np.asarray(b)
        return float(wilcoxon(d, alternative="greater").pvalue) if np.any(d != 0) else 1.0

    summary = pd.DataFrame({k: dict(mean_spearman=tab[k].mean(), p_greater_0=p_pos(tab[k])) for k in tab}).T
    w, base, comb = tab["weights"], tab["clean + dev F1"], tab["weights + clean + dev F1"]
    p_add = p_gain(comb, base)
    go = w.mean() >= GO_RHO and p_pos(w) < ALPHA and p_add < ALPHA
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.round(4).to_csv(out_dir / "article_zoo_by_dataset.csv")
    summary.round(5).to_csv(out_dir / "article_zoo_summary.csv")
    fam = t.assign(r=c.loss).groupby("model").r.std()
    lines = [f"Zoo: {len(t)} models in {t.cfg.nunique()} configurations with 2 or more seeds, {t.dataset.nunique()} datasets.",
             f"Spread of the fresh-draw loss between seeds (sd): {c.loss.std():.4f}; by model: "
             + ", ".join(f"{k} {v:.4f}" for k, v in fam.items()),
             f"Reference: old draw predicts the fresh draw with mean Spearman {tab['old draw (reference)'].mean():.3f}.",
             f"Decision: {'GO' if go else 'STOP'}."]
    for k in sets:
        lines.append(f"{k}: mean Spearman {tab[k].mean():+.3f}, p (> 0) = {p_pos(tab[k]):.3g}")
    lines.append(f"weights added to clean + dev F1: gain {(comb - base).mean():+.3f}, p = {p_add:.3g}")
    lines.append(f"Rule: GO if weights reach mean Spearman >= {GO_RHO} with p < {ALPHA} and add to clean + dev F1 "
                 f"with p < {ALPHA}.")
    (out_dir / "zoo_decision.md").write_text("# Decision (PROTOCOL item 13 c): " + ("GO" if go else "STOP")
                                             + "\n\n" + "\n".join("- " + l for l in lines) + "\n", encoding="utf-8")
    for l in lines:
        print(l, flush=True)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["features", "analyse"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None, help="features: only these families")
    a = ap.parse_args(argv)
    if a.step == "features":
        return features(Path(a.results), a.limit, a.families)
    analyse(Path(a.results), Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
