"""The analysis: small cases with a known answer, and the main numbers of the article from the published rows."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import contrasts as C, new_pairs as N, tables as T  # noqa: E402
from analysis.common import SOURCE, TARGET, effective_robustness, holm, mark_later, spearman, wilcoxon_p  # noqa: E402


def rows(dataset, key, clean, hard, **design):
    base = dict(rep_family="scratch", rep="word", model="pool", handling="zero", emb_init_std=1.0, bpe_vocab=np.nan,
                vocab_cap=np.nan, heads=np.nan, train_frac=1.0, dataset=dataset, run_key=f"{dataset}|{key}")
    return [{**base, **design, "corruption": c, "macro_f1": f} for c, f in ((0.0, clean), (0.2, hard))]


def test_contrast_measures_the_loss_of_a_minus_the_loss_of_b():
    d = pd.DataFrame([r for i in range(6) for r in rows(f"d{i}", "a", 0.8, 0.7) + rows(f"d{i}", "b", 0.8, 0.6, handling="unk_trained")])
    u = C.per_unit(C.prepare(d), next(c for c in C.CONTRASTS if c[0] == "Trained UNK vs zero"))
    assert len(u) == 6 and np.allclose(u.loss, -0.1) and np.allclose(u.clean, 0)


def test_contrast_compares_setups_with_the_same_scale_and_model():
    """Subword composition is used with pooling only. A weak Transformer or another scale must not enter its reference."""
    d = pd.DataFrame([r for i in range(6) for r in rows(f"d{i}", "zero", 0.8, 0.7) + rows(f"d{i}", "small", 0.9, 0.8, emb_init_std=0.02)
                      + rows(f"d{i}", "weak", 0.5, 0.2, model="transformer", heads=4.0)
                      + rows(f"d{i}", "sub", 0.8, 0.7, rep="word_subword", handling="subword_compose")])
    u = C.per_unit(C.prepare(d), next(c for c in C.CONTRASTS if c[0] == "Subword composition vs zero"))
    assert len(u) == 6 and np.allclose(u.clean, 0) and np.allclose(u.loss, 0)


def test_later_models_are_not_in_the_fit_of_effective_robustness():
    d = pd.DataFrame([r for k, f in enumerate((0.5, 0.6, 0.7, 0.8)) for r in rows("d", k, f, f - 0.1)]
                     + rows("d", "bpe", 0.8, 0.4, rep_family="bpe", rep="bpe", bpe_vocab=8000.0, emb_init_std=0.02))
    d = effective_robustness(mark_later(d), 0.0, 0.2).set_index("rep_family").ER
    assert d["scratch"].abs().max() < 0.01 and d["bpe"] < -0.25


def test_effective_robustness_is_zero_on_the_line_and_positive_above_it():
    d = [r for k, f in enumerate((0.5, 0.6, 0.7, 0.8)) for r in rows("d", k, f, f - 0.1)]
    d = effective_robustness(pd.DataFrame(d + rows("d", "enc", 0.8, 0.8, rep_family="pretrained")), 0.0, 0.2)
    assert d[d.rep_family == "scratch"].ER.abs().max() < 0.01 and d[d.rep_family == "pretrained"].ER.item() > 0.08


def test_small_tests():
    assert wilcoxon_p([0, 0, 0]) == 1.0 and np.isnan(wilcoxon_p([]))
    assert holm([0.01, 0.04, np.nan])[0] == pytest.approx(0.02)
    r, p = spearman(np.arange(17), np.arange(17), n=500)
    assert r == pytest.approx(1) and p < 0.01


def test_floor_rule_leaves_out_a_direction_that_was_not_learned():
    d = pd.DataFrame([dict(dataset=n, corruption=SOURCE, dev_macro_f1=f) for n, f in (("p__a__to__b", 0.8), ("p__b__to__a", 0.4))])
    major = {n: N.majority_f1({"x": 50, "y": 50}) for n in d.dataset}
    assert N.learned(d, major) == {"p__a__to__b"}


@pytest.mark.skipif(not (ROOT / "results" / "shift.jsonl.gz").is_file(), reason="needs the published result rows")
def test_main_numbers_of_the_article():
    x = T.Data(ROOT / "results")
    assert x.grid.shape[0] == 23442 and x.shift.shape[0] == 10320
    t = T.table_05_contrasts(x).set_index("contrast")
    enc = t.loc["Pretrained encoder, fine-tuned vs small Transformer"]
    assert enc.clean == pytest.approx(0.065, abs=5e-4) and enc.unseen_loss == pytest.approx(-0.038, abs=5e-4)
    assert enc.shift_loss == pytest.approx(0.047, abs=5e-4) and enc.shift_loss_p == pytest.approx(0.004, abs=5e-4)
    bpe = t.loc["BPE 8k vs words, Transformer"]
    assert bpe.unseen_loss == pytest.approx(-0.096, abs=5e-4) and bpe.unseen_loss_p < 0.001
    f = T.table_10_families(x).set_index("rep_family")
    assert f.loc["pretrained", "loss"] < f.loc["frozen", "loss"] < f.loc["scratch", "loss"]
