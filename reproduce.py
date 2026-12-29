"""Reproduce the article.

    python reproduce.py tables      tables and figures from the result rows (CPU, about 1 minute)
    python reproduce.py train       data, models and all experiments (one NVIDIA GPU, several days)
    python reproduce.py STEP ...    single steps, for example: python reproduce.py data grid

Own runs go to runs/. To make the tables from them: python reproduce.py tables --results runs
Every step can be stopped and started again: finished runs are skipped.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def grid(config, out, data="data/processed", blocks=None):
    return ["-m", "repcov.run", "--grid", f"configs/{config}.yaml", "--data-root", data, "--out", f"runs/{out}.jsonl",
            "--retry-errors"] + (["--blocks", blocks] if blocks else [])


# step: (what it gives, commands)
STEPS = {
    "data": ("the 22 datasets, the 21 domain pairs and the 24 new pairs",
             [["data_prep/github_datasets.py"], ["data_prep/huggingface_datasets.py"], ["data_prep/polemo2_out.py"],
              ["data_prep/shifts.py"], ["data_prep/new_pairs.py"]]),
    "models": ("download of the pretrained models", [["data_prep/models.py"]]),
    "grid": ("clean text and unseen words, 7,484 models: Tables 5, 7 and 8, Figures 3 to 5",
             [["-m", "repcov.launch", "--plan", "configs/grid_streams.yaml"]]),
    "shift": ("domain shift, 4,560 models: Tables 5, 10 and 11", [grid("shift", "shift", "data/shift")]),
    "scale": ("BPE and subword models at the initial scale 0.02, 930 models: Tables 5 to 10 and C2",
              [grid("scale_grid", "grid_scale"), grid("scale_shift", "shift_scale", "data/shift")]),
    "real-words": ("unseen real words: Table 7",
                   [["-m", "repcov.score_real_words", "--results", "runs", "--full-only", "--per-cell", "1"]]),
    "attention": ("attention on the inserted pieces: Table 9", [["-m", "repcov.attention"]]),
    "deletion": ("deleted against replaced words: Section 5.3", [["-m", "repcov.deletion", "--experiment", "corrupt"]]),
    "newer-models": ("newer encoders and random weights: Table 11",
                     [grid("newer_models_grid", "newer_models_grid"),
                      grid("newer_models_shift", "newer_models_shift", "data/shift")]),
    "new-pairs": ("confirmation of the shift result on 24 new pairs",
                  [grid("new_pairs", "new_pairs", "data/new_pairs"), grid("new_pairs_pilot", "new_pairs_pilot", "data/shift"),
                   ["data_prep/random_weights_recipe.py"], grid("new_pairs_random", "new_pairs_random", "data/new_pairs")]),
    "timing": ("training time, speed and energy: Table 6 (run it alone on an idle PC)",
               [["-m", "repcov.timing", "--plan", "configs/timing_benchmark.yaml", "--out", "runs/timing.jsonl"],
                ["-m", "repcov.timing", "--plan", "configs/timing_scale.yaml", "--out", "runs/timing_scale.jsonl"]]),
}
SAVE_WEIGHTS = {"grid", "scale"}   # real-words, attention and deletion use the saved models of the grid


def run(command, save_weights=False):
    env = dict(os.environ, REPCOV_SAVE_WEIGHTS="1" if save_weights else "0")
    print(">", "python", " ".join(command), flush=True)
    code = subprocess.call([sys.executable, *command], cwd=ROOT, env=env)
    if code:
        sys.exit(f"Stopped with code {code}. Fix the problem and run the same command again: finished runs are kept.")


def main(argv=None):
    steps = "\n".join(f"  {k:<14}{v[0]}" for k, v in STEPS.items())
    ap = argparse.ArgumentParser(description=__doc__ + "\nSteps:\n" + steps, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["tables", "train", *STEPS], metavar="STEP")
    ap.add_argument("--results", default="results", help="result rows for the tables (default: results)")
    ap.add_argument("--out", default="output", help="folder for the tables and figures (default: output)")
    a = ap.parse_args(argv)
    for step in (s for x in a.steps for s in (STEPS if x == "train" else [x])):
        if step == "tables":
            for part in ("tables", "new_pairs", "figures"):
                run(["-m", f"analysis.{part}", "--results", a.results, "--out", a.out])
        else:
            (ROOT / "runs").mkdir(exist_ok=True)
            for command in STEPS[step][1]:
                run(command, step in SAVE_WEIGHTS)


if __name__ == "__main__":
    main()
