"""Run all analysis parts. Usage:
python -m analysis.run_all --results results/ --out analysis/out/
"""
import argparse
import os
import time
import traceback

from . import (article_tables, cost, crossover, masking, mechanism, dose_response, heads, mixed, predict, ranks, specificity,
               timing)
from .common import Skip, load_results

PARTS = [("1 dose-response", dose_response), ("2 mixed model", mixed),
         ("3 ranks", ranks), ("4 heads", heads), ("5 prediction", predict),
         ("6 cost", cost), ("7 specificity", specificity)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/")
    ap.add_argument("--out", default="analysis/out/")
    a = ap.parse_args(argv)
    out = a.out.rstrip("/")
    os.makedirs(out, exist_ok=True)
    df, info = load_results(a.results)
    md = ["# Analysis summary", "",
          "Files read: %d. Rows: %d. Rows with status not ok (excluded): %d %s. "
          "Bad lines: %d. Duplicate rows dropped: %d. Rows analysed: %d."
          % (info["n_files"], info["n_rows"], info["n_not_ok"],
             info["status_counts"], info["n_bad_lines"], info["n_duplicates"], len(df)),
          ""]
    if len(df):
        md.append("Datasets: %s." % ", ".join(sorted(df.dataset.unique())))
        md.append("")
        # lr calibration rows are reported apart; main parts use default-lr rows only.
        cal = df[~df["is_default_lr"]]
        if len(cal):
            both = df[df["model"].isin(cal["model"].unique()) & df["dataset"].isin(cal["dataset"].unique())]
            tab = (both.groupby(["dataset", "model", "emb_init_std", "lr"], dropna=False)
                   [["dev_macro_f1", "macro_f1"]].mean().reset_index()) if "dev_macro_f1" in both else None
            if tab is not None:
                tab.to_csv(os.path.join(out, "lr_calibration.csv"), index=False)
                md += ["## lr calibration", "", "- %d rows with a non-default lr; table in lr_calibration.csv "
                       "(mean dev and test macro-F1 per dataset, model, init, lr)." % len(cal), ""]
        df = df[df["is_default_lr"]].reset_index(drop=True)
    status = {}
    for name, mod in PARTS:
        t0 = time.time()
        try:
            if df.empty:
                raise Skip("no usable rows")
            lines = mod.run(df, out)
            status[name] = "done"
            md += ["## %s" % name, ""] + ["- " + l for l in lines] + [""]
        except Skip as e:
            status[name] = "skipped"
            print("SKIPPED part %s: %s" % (name, e))
            md += ["## %s" % name, "", "- Skipped: %s" % e, ""]
        except Exception as e:
            status[name] = "failed"
            traceback.print_exc()
            md += ["## %s" % name, "", "- Failed: %r" % e, ""]
        print("part %s: %s (%.1f s)" % (name, status[name], time.time() - t0))
    name = "8 timing benchmark"  # reads <results>/timing/*.jsonl, not the grid rows
    try:
        lines = timing.run(a.results, out)
        status[name] = "done"
        md += ["## %s" % name, ""] + ["- " + l for l in lines] + [""]
    except Skip as e:
        status[name] = "skipped"
        md += ["## %s" % name, "", "- Skipped: %s" % e, ""]
    except Exception as e:
        status[name] = "failed"
        traceback.print_exc()
        md += ["## %s" % name, "", "- Failed: %r" % e, ""]
    print("part %s: %s" % (name, status[name]))
    name = "9 article tables"  # every change in the article with its p-value
    try:
        if df.empty:
            raise Skip("no usable rows")
        lines = article_tables.run(df, out, a.results)
        status[name] = "done"
        md += ["## %s" % name, ""] + ["- " + l for l in lines] + [""]
    except Skip as e:
        status[name] = "skipped"
        md += ["## %s" % name, "", "- Skipped: %s" % e, ""]
    except Exception as e:
        status[name] = "failed"
        traceback.print_exc()
        md += ["## %s" % name, "", "- Failed: %r" % e, ""]
    print("part %s: %s" % (name, status[name]))
    name = "10 crossover and real-word control"  # RoBERTa advantage by level; I3R rows if present
    try:
        if df.empty:
            raise Skip("no usable rows")
        lines = crossover.run(df, out, a.results)
        status[name] = "done"
        md += ["## %s" % name, ""] + ["- " + l for l in lines] + [""]
    except Skip as e:
        status[name] = "skipped"
        md += ["## %s" % name, "", "- Skipped: %s" % e, ""]
    except Exception as e:
        status[name] = "failed"
        traceback.print_exc()
        md += ["## %s" % name, "", "- Failed: %r" % e, ""]
    print("part %s: %s" % (name, status[name]))
    name = "11 mechanism"  # needs results/mechanism.jsonl (repcov.mechanism)
    try:
        lines = mechanism.run(out, a.results)
        status[name] = "done"
        md += ["## %s" % name, ""] + ["- " + l for l in lines] + [""]
    except Skip as e:
        status[name] = "skipped"
        md += ["## %s" % name, "", "- Skipped: %s" % e, ""]
    except Exception as e:
        status[name] = "failed"
        traceback.print_exc()
        md += ["## %s" % name, "", "- Failed: %r" % e, ""]
    print("part %s: %s" % (name, status[name]))
    name = "12 masking control and natural shift"  # needs results/masking.jsonl (repcov.masking)
    try:
        lines = masking.run(out, a.results)
        status[name] = "done"
        md += ["## %s" % name, ""] + ["- " + l for l in lines] + [""]
    except Skip as e:
        status[name] = "skipped"
        md += ["## %s" % name, "", "- Skipped: %s" % e, ""]
    except Exception as e:
        status[name] = "failed"
        traceback.print_exc()
        md += ["## %s" % name, "", "- Failed: %r" % e, ""]
    print("part %s: %s" % (name, status[name]))
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    return status


if __name__ == "__main__":
    main()
