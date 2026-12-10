"""Run the analysis on synthetic results and check the known effects."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from analysis import run_all, synthetic  # noqa: E402


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    res = root / "results"
    res.mkdir()
    synthetic.write(str(res / "runs_synth.jsonl"), n_datasets=6)
    o = str(root / "out")
    status = run_all.main(["--results", str(res), "--out", o])
    return o, status


def test_all_parts_done(out):
    o, status = out
    grid = {k: v for k, v in status.items()
            if not k.startswith(("8 ", "10 ", "11 ", "12 "))}  # 8: timing; 10: RoBERTa; 11, 12: own result files
    assert set(grid.values()) == {"done"}, status
    assert status["8 timing benchmark"] == "skipped"


def test_timing_session_factor(tmp_path):
    """Session-1 rows are scaled to the session-2 level by the median ratio of the pairs."""
    import json as _json
    from analysis import timing
    (tmp_path / "timing").mkdir()
    rows = []
    for ds in ("a", "b", "c"):
        for sess, ts in ((1, "2026-11-28T01:00:00+00:00"), (2, "2026-11-28T03:00:00+00:00")):
            base = 100.0 if sess == 1 else 90.0
            rows.append(dict(dataset=ds, rep="word", model="pool", handling="zero", seed=0, status="ok",
                             timestamp=ts, macro_f1=0.8, train_wall_s=base, train_s_per_epoch=base / 10,
                             train_gpu_energy_above_idle_J=base * 10, infer_wall_s=1.0, infer_docs_per_s=1000.0,
                             infer_gpu_energy_above_idle_J=5.0, latency_ms_p50=1.0, latency_ms_p95=2.0,
                             peak_vram_mb=100.0))
    (tmp_path / "timing" / "t.jsonl").write_text("".join(_json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    out.mkdir()
    lines = timing.run(str(tmp_path), str(out))
    f = pd.read_csv(out / "timing_session_factors.csv").set_index("metric")
    assert abs(f.loc["train_wall_s", "factor"] - 0.9) < 1e-9
    s = pd.read_csv(out / "timing_summary.csv")
    assert abs(s.train_s.iloc[0] - 90.0) < 1e-9 and "session 1: 3" in lines[0]
    # A one-session rerun becomes the primary result; run 1 is then only a check.
    rerun = [dict(r, timestamp="2026-11-29T00:00:00+00:00", train_wall_s=92.0) for r in rows if r["timestamp"] < "2026-11-28T02"]
    (tmp_path / "timing" / timing.RUN2_FILE).write_text("".join(_json.dumps(r) + "\n" for r in rerun))
    lines = timing.run(str(tmp_path), str(out))
    s = pd.read_csv(out / "timing_summary.csv")
    c = pd.read_csv(out / "timing_run_check.csv").set_index("metric")
    assert abs(s.train_s.iloc[0] - 92.0) < 1e-9
    assert abs(c.loc["train_wall_s", "ratio_adj"] - 90.0 / 92.0) < 1e-9
    assert any("Run 2 rows: 3" in x for x in lines)


def test_outputs_written(out):
    o, _ = out
    names = ["dose_response_slopes.csv", "dose_response_slopes.md",
             "fig_dose_response_under5.png", "fig_dose_response_under5.pdf",
             "mixed_coefficients.csv", "ranks_average.csv",
             "fig_critical_difference.png", "fig_critical_difference.pdf",
             "heads_gain.csv", "heads_slopes.csv", "fig_heads.png",
             "predict_summary.csv", "predict_per_dataset.csv", "cost.csv",
             "specificity.csv", "fig_specificity.png", "SUMMARY.md"]
    for n in names:
        assert os.path.getsize(os.path.join(o, n)) > 0, n
    txt = open(os.path.join(o, "SUMMARY.md")).read()
    assert "not ok (excluded): 5" in txt


def test_dose_response_negative(out):
    t = pd.read_csv(os.path.join(out[0], "dose_response_slopes.csv"))
    u = t[(t.x == "under5_rate") & (t.rep_family == "scratch")]
    assert (u.slope < 0).mean() > 0.9
    assert (u.ci_high < 0).mean() > 0.8
    rr = t[(t.x == "random_mass") & (t.handling == "random_rows")]
    assert rr.slope.median() < 0


def test_mixed_sign(out):
    t = pd.read_csv(os.path.join(out[0], "mixed_coefficients.csv")).set_index("term")
    assert t.loc["under5_rate", "coef"] < -0.1
    assert os.path.exists(os.path.join(out[0], "mixed_model_used.txt"))


def test_ranks(out):
    t = pd.read_csv(os.path.join(out[0], "ranks_average.csv"))
    assert "bert" in t.cfg.iloc[0]


def test_heads_slope(out):
    t = pd.read_csv(os.path.join(out[0], "heads_slopes.csv"))
    p = t[(t.dataset == "POOLED")]
    assert (p.slope_per_doubling < 0).all()
    assert (p.slope_per_doubling > -0.1).all()


def test_predict(out):
    s = pd.read_csv(os.path.join(out[0], "predict_summary.csv")).set_index("method")
    assert s.loc["coverage_ridge", "mean_tau"] > 0.3
    assert set(s.index) >= {"baseline_log_n", "baseline_fertility_cont", "baseline_zipf"}
    assert s.loc["coverage_ridge", "mean_regret"] < 0.1


def test_cost(out):
    c = pd.read_csv(os.path.join(out[0], "cost.csv")).set_index("method")
    assert c.loc["coverage_ridge", "saved_gpu_h"] > 0


def test_specificity_positive_steeper(out):
    t = pd.read_csv(os.path.join(out[0], "specificity.csv"))
    a = t[t.subset == "all"]
    # slope is more negative for specific domains: rho is negative
    assert a.spearman_rho.iloc[0] < -0.5


def test_skip_without_rows(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "x.jsonl").write_text("")
    st = run_all.main(["--results", str(tmp_path / "r"), "--out", str(tmp_path / "o")])
    assert set(st.values()) == {"skipped"}
    assert (tmp_path / "o" / "SUMMARY.md").exists()


def test_corruption_slope_flat_axis_left_out():
    """BPE: corruption does not move under5_rate, so the run is left out there and counted on fertility."""
    from analysis.dose_response import corruption_slope_table
    rows = []
    for k in range(3):
        for rho, f1 in ((0.0, 0.80), (0.1, 0.75), (0.2, 0.70)):
            rows.append(dict(run_key="w%d" % k, dataset="d", rep_family="scratch", handling="zero",
                             emb_init_std=1.0, corruption=rho, macro_f1=f1 - 0.01 * k,
                             under5_rate=0.05 + rho * 0.75, random_mass=0.0, fertility=1.0))
            rows.append(dict(run_key="b%d" % k, dataset="d", rep_family="bpe", handling=None,
                             emb_init_std=1.0, corruption=rho, macro_f1=f1 - 0.02 * k,
                             under5_rate=0.0001 + rho * 0.001, random_mass=0.0, fertility=1.2 + rho * 4.5))
    t = corruption_slope_table(pd.DataFrame(rows), n_boot=200)
    u = t[t.x == "under5_rate"]
    assert set(u.rep_family) == {"scratch"} and (u.slope < 0).all()
    f = t[t.x == "fertility"]
    assert set(f.rep_family) == {"bpe"} and (f.slope < 0).all()


def test_article_tables(out):
    """Part 9 writes the article tables; every change has a p-value."""
    o, status = out
    assert status["9 article tables"] == "done"
    c = pd.read_csv(os.path.join(o, "article_slope_cells.csv"))
    ok = c.p.notna()
    assert ok.any()
    # The bootstrap p-value and the 95 % interval come from the same resamples.
    assert ((c.ci_high[ok] < 0) <= (c.p[ok] < 0.05)).all()
    g = pd.read_csv(os.path.join(o, "article_mixed_groups.csv"))
    assert g.p.between(0, 1).all()
    t = pd.read_csv(os.path.join(o, "article_predict_per_dataset.csv"))
    assert t.tau_p.between(0, 1).all()


def test_fmt_p():
    from analysis.article_tables import fmt_p, holm
    assert fmt_p(0.0004) == "<0.001"
    assert fmt_p(0.0123) == "0.012"
    assert fmt_p(0.37) == "0.37"
    assert fmt_p(float("nan")) == "n.a."
    h = holm([0.01, 0.04, float("nan")])
    assert abs(h[0] - 0.02) < 1e-12 and abs(h[1] - 0.04) < 1e-12 and h[2] != h[2]


def test_ridge_loo_matches_sklearn():
    """The closed-form leave-one-out choice equals RidgeCV, and the fit equals Ridge."""
    import numpy as np
    from sklearn.linear_model import Ridge, RidgeCV
    from analysis.predict import ALPHAS, ridge_loo
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6))
    y = x @ rng.normal(size=6) + rng.normal(scale=0.5, size=300)
    xte = rng.normal(size=(20, 6))
    pred, alpha = ridge_loo(x, y, xte)
    assert np.isclose(alpha, RidgeCV(alphas=ALPHAS).fit(x, y).alpha_)
    assert np.allclose(pred, Ridge(alpha=alpha).fit(x, y).predict(xte), atol=1e-9)


def test_real_rows_are_kept_apart(tmp_path):
    import json
    from analysis.common import load_results
    rows = [dict(run_key="a", dataset="d", corruption=0.0, macro_f1=0.5, rep="r", model="m"),
            dict(run_key="a", dataset="d", corruption=0.0, macro_f1=0.5, rep="r", model="m",
                 corruption_kind="real")]
    (tmp_path / "x.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    pseudo, _ = load_results(str(tmp_path))
    real, _ = load_results(str(tmp_path), kind="real")
    assert len(pseudo) == 1 and len(real) == 1


def test_mechanism_tables(tmp_path):
    import json
    from analysis import mechanism
    rows = []
    for i, ds in enumerate(["a", "b", "c", "d", "e", "f"]):
        key = "k%d" % i
        for v, f1, att in [("clean", 0.8, None), ("pseudo", 0.7, 0.3), ("real", 0.65, 0.25),
                           ("real_whole", 0.72, 0.1), ("real_split", 0.6, 0.3)]:
            rows.append(dict(source_run_key=key, dataset=ds, rep="r", version=v, macro_f1=f1 + 0.01 * i,
                             flip_rate=0.1, cls_cos_dist=0.8 - f1, att_inserted=att, att_ratio=1.0,
                             piece_share=0.2))
    (tmp_path / "mechanism.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    d = mechanism.load(str(tmp_path))
    s = mechanism.summary(d).set_index("version")
    assert abs(s.loc["pseudo", "loss"] + 0.1) < 1e-9
    t = mechanism.tests(d)
    assert set(t.comparison) == {"real vs pseudo", "real_whole vs real_split"}
