"""Check which saved weights exist on disk (step for the real-word control I3R).

Reads every results/*.jsonl row with a weights_path, checks the folder and its files, and writes
results/weights_inventory.csv (one row per run_key) and a summary per family and model to the screen
and to results/weights_inventory_summary.txt.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
rows = {}
for f in glob.glob(os.path.join(root, "results", "*.jsonl")):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("weights_path") and r.get("run_key") not in rows:
            rows[r["run_key"]] = r

out, summ = [], defaultdict(lambda: [0, 0, 0.0])
for k, r in rows.items():
    p = r["weights_path"]
    ok = os.path.isdir(p) and os.path.isfile(os.path.join(p, "run.json"))
    files = os.listdir(p) if os.path.isdir(p) else []
    mb = sum(os.path.getsize(os.path.join(p, x)) for x in files if os.path.isfile(os.path.join(p, x))) / 1e6
    out.append(dict(run_key=k, dataset=r.get("dataset"), rep_family=r.get("rep_family"), model=r.get("model"),
                    rep=r.get("rep"), handling=r.get("handling"), train_frac=r.get("train_frac"),
                    vocab_cap=r.get("vocab_cap"), seed=r.get("seed"), emb_init_std=r.get("emb_init_std"),
                    exists=int(ok), n_files=len(files), mb=round(mb, 2), weights_path=p))
    s = summ[(r.get("rep_family"), r.get("model"))]
    s[0] += 1
    s[1] += int(ok)
    s[2] += mb

with open(os.path.join(root, "results", "weights_inventory.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
lines = ["family model recorded exists GB"]
lines += ["%s %s %d %d %.1f" % (fam, m, a, b, c / 1e3) for (fam, m), (a, b, c) in sorted(summ.items(), key=str)]
lines.append("total %d %d %.1f" % (sum(v[0] for v in summ.values()), sum(v[1] for v in summ.values()),
                                   sum(v[2] for v in summ.values()) / 1e3))
text = "\n".join(lines)
print(text)
open(os.path.join(root, "results", "weights_inventory_summary.txt"), "w").write(text + "\n")
sys.exit(0)
