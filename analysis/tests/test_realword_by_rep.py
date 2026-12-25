import pandas as pd

from analysis.realword_by_rep import losses, table


def _frames():
    grid, real = [], []
    for i in range(8):
        for rep, extra in (("tfidf_word", 0.0), ("tfidf_char", 0.02 + i / 1000)):
            key = f"{rep}-{i}"
            base = dict(dataset=f"d{i}", rep_family="sparse", rep=rep, handling="none", train_frac=1.0)
            grid += [dict(base, run_key=key, corruption=c, macro_f1=f) for c, f in ((0.0, 0.8), (0.2, 0.7))]
            real.append(dict(base, run_key="r" + key, source_run_key=key, corruption=0.2, macro_f1=0.7 - extra))
    return pd.DataFrame(grid), pd.DataFrame(real)


def test_equal_losses_give_p_one_and_larger_real_loss_is_found():
    t = table(losses(*_frames())).set_index("rep")
    assert t.loc["tfidf_word", "p"] == 1.0
    assert t.loc["tfidf_word", "max_abs_diff"] < 1e-9
    assert t.loc["tfidf_char", "diff"] > 0.02
    assert t.loc["tfidf_char", "p"] < 0.01
