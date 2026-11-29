"""Part 2: mixed model of dF1 on under5_rate, handling and rep_family."""
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats

from .common import Skip, mean_over_seeds, reference_f1, save_table


def _design(d, extra=" + log_n", inter="under5_rate"):
    fam = "C(rep_family, Treatment('sparse'))" if "sparse" in set(d.rep_family) \
        else "C(rep_family)"
    hnd = "C(handling, Treatment('none'))" if "none" in set(d.handling) \
        else "C(handling)"
    x = patsy.dmatrix("%s * %s + %s%s" % (inter, hnd, fam, extra), d,
                      return_type="dataframe")
    keep, dropped = [], []
    for c in x.columns:
        if np.linalg.matrix_rank(x[keep + [c]].values) > len(keep):
            keep.append(c)
        else:
            dropped.append(c)
    return x[keep], dropped


def _fit(y, x, groups, re_slope, u5):
    z = None
    if re_slope:
        z = pd.DataFrame({"icpt": 1.0, "under5_rate": u5.values}, index=x.index)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for method in ["lbfgs", "bfgs"]:
            try:
                res = sm.MixedLM(y, x, groups=groups, exog_re=z).fit(
                    method=method, maxiter=300, reml=True)
            except Exception:
                continue
            bad = any("onverg" in str(m.message) for m in w)
            if res.converged and not bad and np.isfinite(res.llf):
                return res
    return None


def run(df, out):
    ref = reference_f1(df)
    m = mean_over_seeds(df).dropna(subset=["under5_rate", "macro_f1"])
    m = m[m.dataset.isin(ref.index)].copy()
    if m.dataset.nunique() < 3:
        raise Skip("need at least 3 datasets with the reference config "
                   "(tfidf_word, lr, frac 1, rho 0)")
    m["dF1"] = m["macro_f1"] - m["dataset"].map(ref)
    m["log_n"] = np.log(m["n_train_used"].clip(lower=1))
    m = m.reset_index(drop=True)
    x, dropped = _design(m)
    res = _fit(m["dF1"], x, m["dataset"], True, m["under5_rate"])
    model = "random intercept and random slope on under5_rate"
    if res is None:
        res = _fit(m["dF1"], x, m["dataset"], False, m["under5_rate"])
        model = "random intercept only (random slope did not converge)"
    if res is None:
        raise Skip("mixed model did not converge")
    rows = []
    for name in x.columns:
        b, se = res.fe_params[name], res.bse_fe[name]
        z = b / se if se > 0 else np.nan
        rows.append(dict(term=name, coef=b, se=se, z=z,
                         p=2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan,
                         ci_low=b - 1.96 * se, ci_high=b + 1.96 * se))
    tab = pd.DataFrame(rows)
    save_table(tab, out, "mixed_coefficients",
               "MixedLM fixed effects. Model: " + model)
    cre = pd.DataFrame(np.atleast_2d(res.cov_re))
    save_table(cre, out, "mixed_random_cov", "Random effect covariance")
    with open(out + "/mixed_model_used.txt", "w", encoding="utf-8") as fh:
        fh.write(model + "\n")
        fh.write("n_obs=%d n_datasets=%d\n" % (len(m), m.dataset.nunique()))
        fh.write("dropped collinear columns: %s\n" % dropped)
    b = tab.set_index("term")["coef"]
    lines2 = _within_run(df, out)
    return lines2 + ["Main model (with log n_train_used covariate) used: %s." % model,
            "Fixed effect of under5_rate (handling none): %.3f (n=%d, %d datasets)."
            % (b.get("under5_rate", np.nan), len(m), m.dataset.nunique())]


def _within_run(df, out):
    """Second model: dF1_run = F1(rho) - F1(rho=0) on d_under5, random intercept."""
    d = df.dropna(subset=["under5_rate"])
    base = d[d.corruption == 0].set_index("run_key")[["macro_f1", "under5_rate"]]
    w = d[d.corruption > 0].join(base, on="run_key", rsuffix="_0", how="inner")
    if len(w) < 30 or w.dataset.nunique() < 2:
        return ["Within-run model skipped: too few runs with rho > 0."]
    w = w.assign(dF1_run=w.macro_f1 - w.macro_f1_0,
                 d_under5=w.under5_rate - w.under5_rate_0).reset_index(drop=True)
    x, dropped = _design(w, extra="", inter="d_under5")
    res = _fit(w["dF1_run"], x, w["dataset"], False, None)
    if res is None:
        return ["Within-run model did not converge."]
    rows = []
    for name in x.columns:
        b, se = res.fe_params[name], res.bse_fe[name]
        z = b / se if se > 0 else np.nan
        rows.append(dict(term=name, coef=b, se=se, z=z,
                         p=2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan))
    tab = pd.DataFrame(rows)
    save_table(tab, out, "mixed_within_run_coefficients",
               "Within-run MixedLM: dF1_run ~ d_under5 * handling + (1 | dataset)")
    b = tab.set_index("term")["coef"].get("d_under5", np.nan)
    return ["Within-run mixed model (d_under5, handling none baseline): %.3f (n=%d)."
            % (b, len(w))]
