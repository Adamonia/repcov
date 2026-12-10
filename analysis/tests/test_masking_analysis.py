"""Decision rule of the masking control (PROTOCOL item 12 c), on synthetic values."""
import numpy as np
import pandas as pd

from analysis import masking as A

N = 22


def make(gain_p, gain_r, cost, loss_p=0.07, loss_r=0.09, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(N):
        b = 0.8 + rng.normal(0, 0.05)
        e = lambda: rng.normal(0, 0.003)  # noqa: E731
        rows.append({"source_run_key": f"k{i}", "dataset": f"d{i}", "family": "pretrained", "rep": "roberta",
                     "clean|none": b, "clean|unseen": b - cost + e(),
                     "pseudo|none": b - loss_p, "pseudo|unseen": b - loss_p + gain_p + e(),
                     "pseudo|inserted": b - 0.03, "real|none": b - loss_r,
                     "real|unseen": b - loss_r + gain_r + e(), "real|inserted": b - 0.03,
                     "delete|none": b - 0.03})
    tfidf = pd.DataFrame({"pseudo": 0.02, "real": 0.02}, index=[f"d{i}" for i in range(N)])
    return A.add_diffs(pd.DataFrame(rows)), tfidf


def shift(gain, cost):
    return pd.DataFrame([dict(family="Fine-tuned", rep="xlm-r", runs=3, fix_gain_out=gain, fix_cost_in=cost)])


def test_go_stop_and_shift_decides():
    w, t = make(0.04, 0.04, 0.005)
    assert A.decision(w, t, pd.DataFrame())[0] == "GO"           # R = 0.8 and 0.57, cost 0.005
    w, t = make(0.005, 0.04, 0.005)
    assert A.decision(w, t, pd.DataFrame())[0] == "STOP"         # R = 0.1
    w, t = make(0.04, 0.04, 0.03)
    assert A.decision(w, t, pd.DataFrame())[0] == "STOP"         # cost above 0.02
    w, t = make(0.018, 0.04, 0.005)                               # R = 0.36: the shift test decides
    assert A.decision(w, t, shift(0.01, 0.0))[0] == "GO"
    assert A.decision(w, t, shift(-0.01, 0.0))[0] == "STOP"
    assert A.decision(w, t, shift(0.01, 0.02))[0] == "STOP"
    assert A.decision(w, t, pd.DataFrame())[0] == "UNDECIDED"
    verdict, lines = A.decision(w, t, pd.DataFrame())
    assert any("R = G / E = 0.36" in l for l in lines)


def test_tables():
    w, _ = make(0.04, 0.04, 0.005)
    t = A.family_table(w)
    row = t[t.measure == "fix_gain_pseudo"].iloc[0]
    assert abs(row["mean"] - 0.04) < 0.003 and row.p < 0.001 and row.n_datasets == N
    c = A.condition_table(w)
    assert c.loc[0, "family"] == "Fine-tuned" and abs(c.loc[0, "clean|none"] - c.loc[0, "pseudo|none"] - 0.07) < 1e-9
    assert "clean / none" in A._plain(c).columns
