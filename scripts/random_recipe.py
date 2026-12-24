"""Choose the learning rate of the random-weights encoder from the pilot (PROTOCOL item 19).

Rule: the highest mean development macro-F1 over the pilot datasets; a tie goes to the lower rate.
Writes configs/stage_e_random.yaml with the chosen recipe. Test scores are not read.
"""
import collections
import json
import sys

ROWS, OUT = "results/runs_stage_e_pilot.jsonl", "configs/stage_e_random.yaml"


def choose(rows):
    dev = collections.defaultdict(dict)
    for r in rows:
        if r.get("status") == "ok":
            dev[r["rep"]][r["dataset"]] = r["dev_macro_f1"]
    full = max(len(v) for v in dev.values())
    mean = {rep: sum(v.values()) / len(v) for rep, v in dev.items() if len(v) == full}
    lr = lambda rep: float(rep.split("lr=")[1].split(",")[0])
    return max(mean, key=lambda rep: (round(mean[rep], 4), -lr(rep))), mean


def main():
    with open(ROWS, encoding="utf-8") as f:
        best, mean = choose([json.loads(x) for x in f if x.strip()])
    for rep, m in sorted(mean.items()):
        print(f"{rep}: mean dev macro-F1 {m:.4f}{'  <- chosen' if rep == best else ''}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("# Written by scripts/random_recipe.py from the pilot (PROTOCOL item 19).\n"
                "defaults:\n  datasets: [\"@local_datasets\"]\n  corruption: [-1.0, 0.0]\n  train_frac: 1.0\n  seed: 0\n"
                f"blocks:\n  - name: R1_random\n    model: finetune\n    rep: [\"{best}\"]\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
