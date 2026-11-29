"""Part 6: compute of the full grid vs the configs chosen by predict.py."""
import pandas as pd

from .common import Skip, save_table
from .predict import loo


def _runs(df):
    """One row per run: train_time_s is repeated for each rho."""
    d = df.copy()
    if d["run_key"].isna().all():
        d["run_key"] = (d["dataset"] + d["cfg"] + d["train_frac"].astype(str)
                        + d["seed"].astype(str))
    return d.drop_duplicates("run_key")


def _hours(d):
    gpu = d["device"].astype(str).str.startswith("cuda") if "device" in d \
        else pd.Series(False, index=d.index)
    return d["train_time_s"].sum() / 3600.0, d.loc[gpu, "train_time_s"].sum() / 3600.0


def run(df, out):
    if df["train_time_s"].notna().sum() == 0:
        raise Skip("no train_time_s values")
    pick = loo(df)
    runs = _runs(df)
    full_all, full_all_gpu = _hours(runs)
    sets = sorted(pick.dataset.unique())
    r1 = runs[(runs.train_frac == 1.0) & runs.dataset.isin(sets)]
    full_1, full_1_gpu = _hours(r1)
    rows = []
    for method, g in pick.groupby("method"):
        ch = pd.concat([r1[(r1.dataset == r.dataset) & (r1.cfg == r.chosen_cfg)]
                        for r in g.itertuples()])
        h, hg = _hours(ch)
        rows.append(dict(
            method=method, full_grid_h=full_all, full_grid_gpu_h=full_all_gpu,
            full_frac1_h=full_1, chosen_h=h, chosen_gpu_h=hg,
            saved_h=full_all - h, saved_gpu_h=full_all_gpu - hg,
            saved_vs_frac1_gpu_h=full_1_gpu - hg,
            share_saved=1 - h / full_all if full_all > 0 else float("nan"),
            mean_regret=g.regret.mean()))
    tab = pd.DataFrame(rows)
    save_table(tab, out, "cost", "Compute of full grid vs chosen configs (hours)")
    c = tab[tab.method == "coverage_ridge"].iloc[0]
    return ["Full grid: %.2f h (%.2f GPU h). Chosen configs only: %.2f h (%.2f GPU h)."
            % (c.full_grid_h, c.full_grid_gpu_h, c.chosen_h, c.chosen_gpu_h),
            "GPU hours saved: %.2f (%.1f %% of all hours). Mean regret: %.4f macro-F1."
            % (c.saved_gpu_h, 100 * c.share_saved, c.mean_regret)]
