"""Part 5: leave-one-dataset-out prediction of dF1 from coverage metrics."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from .common import Skip, mean_over_seeds, reference_f1, save_table

FULL = ["oov_rate", "under5_rate", "under20_rate", "random_mass", "fertility",
        "cont_word_rate", "trunc_rate", "jsd_train_test", "domain_specificity",
        "log_n"]
METHODS = {
    "coverage_ridge": FULL,
    "baseline_log_n": ["log_n"],
    "baseline_fertility_cont": ["fertility", "cont_word_rate"],
    "baseline_zipf": ["zipf_alpha"],
    "prior_family_handling": [],
}


ALPHAS = np.logspace(-2, 3, 12)
GCV_TOL = 1e-9      # LOO errors closer than this (relative) count as tied; true gaps here are >= 1e-7
PRED_DECIMALS = 12  # rounded predictions: floating-point noise cannot reorder tied setups


def ridge_loo(xtr, y, xte, alphas=ALPHAS, tol=GCV_TOL):
    """Ridge regression with an unpenalised intercept. The alpha is chosen by the exact
    leave-one-out error (closed form from the SVD of the centred design). Alphas within tol of
    the best error are tied, and the largest of them is taken. Thus the choice does not depend
    on the rounding noise of the platform or the library version. Returns (predictions, alpha)."""
    xtr, y, xte = np.asarray(xtr, float), np.asarray(y, float), np.asarray(xte, float)
    xm, ym, n = xtr.mean(axis=0), y.mean(), len(y)
    u, s, vt = np.linalg.svd(xtr - xm, full_matrices=False)
    keep = s > s.max() * 1e-12 if s.size else np.zeros(0, bool)
    u, s, vt = u[:, keep], s[keep], vt[keep]
    uty = u.T @ (y - ym)
    errs = []
    for a in alphas:
        f = s ** 2 / (s ** 2 + a)
        lev = (u ** 2) @ f + 1.0 / n            # leverage, intercept included
        errs.append(np.mean(((y - ym - u @ (f * uty)) / (1.0 - lev)) ** 2))
    errs = np.asarray(errs)
    alpha = float(np.max(np.asarray(alphas)[errs <= errs.min() * (1.0 + tol)]))
    beta = vt.T @ (s / (s ** 2 + alpha) * uty)
    return np.round(ym + (xte - xm) @ beta, PRED_DECIMALS), alpha


def build_units(df):
    """One row per config and intervention, mean over seeds, with dF1."""
    ref = reference_f1(df)
    m = mean_over_seeds(df)
    m = m[m.dataset.isin(ref.index)].copy()
    m["dF1"] = m["macro_f1"] - m["dataset"].map(ref)
    m["log_n"] = np.log(m["n_train_used"].clip(lower=1))
    return m.reset_index(drop=True)


def _matrix(tr, te, feats):
    """Scaled numeric features plus one-hot rep_family and handling."""
    cols = [c for c in feats if tr[c].notna().any()]
    dum = pd.get_dummies(pd.concat([tr, te])[["rep_family", "handling"]]).astype(float)
    dtr, dte = dum.iloc[:len(tr)].values, dum.iloc[len(tr):].values
    if not cols:
        return dtr, dte
    med = tr[cols].median()
    sc = StandardScaler().fit(tr[cols].fillna(med))
    xtr = np.hstack([sc.transform(tr[cols].fillna(med)), dtr])
    xte = np.hstack([sc.transform(te[cols].fillna(med)), dte])
    return xtr, xte


def loo(df, methods=None):
    """Return a table with tau, regret and chosen config per dataset and method."""
    u = build_units(df).dropna(subset=["under5_rate"])
    sets = sorted(u.dataset.unique())
    if len(sets) < 3:
        raise Skip("need at least 3 datasets with the reference config")
    rows = []
    for ds in sets:
        tr = u[u.dataset != ds]
        te = u[(u.dataset == ds) & (u.train_frac == 1.0) & (u.corruption == 0)]
        te = te.reset_index(drop=True)
        if len(te) < 3:
            continue
        for name, feats in (methods or METHODS).items():
            xtr, xte = _matrix(tr, te, feats)
            pred, alpha = ridge_loo(xtr, tr["dF1"].values, xte)
            tau, tau_p = (stats.kendalltau(pred, te["dF1"]) if np.ptp(pred) > 1e-12
                          else (0.0, 1.0))
            best = int(np.argmax(pred))
            rows.append(dict(method=name, dataset=ds, n_configs=len(te),
                             tau=0.0 if np.isnan(tau) else tau,
                             tau_p=1.0 if np.isnan(tau_p) else tau_p,
                             regret=te["macro_f1"].max() - te["macro_f1"][best],
                             chosen_cfg=te["cfg"][best], alpha=alpha))
    if not rows:
        raise Skip("no held-out dataset has >= 3 configs at frac 1.0, rho 0")
    return pd.DataFrame(rows)


def run(df, out):
    t = loo(df)
    save_table(t, out, "predict_per_dataset", "Leave-one-dataset-out results")
    s = t.groupby("method", as_index=False).agg(
        mean_tau=("tau", "mean"), mean_regret=("regret", "mean"),
        n_datasets=("dataset", "nunique"))
    save_table(s, out, "predict_summary", "Mean tau and regret per method")
    return ["%s: mean tau %.3f, mean regret %.4f" % (r.method, r.mean_tau, r.mean_regret)
            for r in s.itertuples()]
