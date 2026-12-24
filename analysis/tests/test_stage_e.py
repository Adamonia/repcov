import numpy as np
import pandas as pd

from analysis.stage_e import analyse, majority_f1


def _runs(gain, dev_small=0.8, pairs=12):
    rng, rows = np.random.default_rng(0), []

    def add(ds, fam, rep, model, seed, src, tgt, dev, **kw):
        base = dict(dataset=ds, rep_family=fam, rep=rep, model=model, seed=seed, handling="none", emb_init_std=None, heads=None)
        base.update(kw)
        key = f"{ds}|{fam}|{rep}|{model}|{base['handling']}|{seed}"
        rows.extend(dict(base, run_key=key, corruption=c, macro_f1=f, dev_macro_f1=dev) for c, f in ((-1.0, src), (0.0, tgt)))
    for i in range(pairs):
        for a, b in (("x", "y"), ("y", "x")):
            ds, n = f"p{i}__{a}__to__{b}", rng.normal(0, 0.01)
            for s in range(3):
                add(ds, "scratch", "word", "transformer", s, 0.80 + n, 0.60 + n, dev_small, handling="zero", emb_init_std=0.02, heads=4)
                add(ds, "pretrained", "roberta", "finetune", s, 0.90 + n, 0.70 + gain + n, 0.9)
            for k, f in enumerate((0.70, 0.75, 0.85)):
                add(ds, "sparse", f"s{k}", "lr", 0, f, f - 0.2, f)
            add(ds, "random_init", "random:roberta", "finetune", 0, 0.75, 0.55, 0.75)
    df = pd.DataFrame(rows)
    return df, {d: 0.33 for d in df.dataset.unique()}


def test_effect_is_found_and_no_effect_is_not():
    t, info, _ = analyse(*_runs(0.05))
    assert t.loc[0, "p"] < 0.05 and abs(t.loc[0, "effect"] - 0.05) < 1e-6 and t.loc[0, "pairs"] == 12
    assert not info["left_out"]
    t, _, _ = analyse(*_runs(-0.05))
    assert t.loc[0, "p"] > 0.5


def test_floor_rule_leaves_out_tasks_that_were_not_learned():
    t, info, _ = analyse(*_runs(0.05, dev_small=0.40))
    assert t.loc[0, "pairs"] == 0 and len(info["left_out"]) == 24
    assert t[t.test.str.startswith("Loss, all")].pairs.iloc[0] == 12


def test_majority():
    assert abs(majority_f1(["a"] * 5 + ["b"] * 5) - 1 / 3) < 1e-9
