# repcov on the Windows PC (RTX 4090)

## Before you start

- Windows 10 or 11, current NVIDIA driver, Python 3.10 to 3.13 installed ("Add python.exe to PATH").
- About 25 GB free disk space on C: (Python packages about 6 GB, models about 8 GB, datasets and caches about 4 GB).
- The Python environment and caches go to `%LOCALAPPDATA%\repcov` (outside OneDrive). Only code, data, results and logs stay in the project folder.
- Set Windows sleep to "Never" while the grid runs (Settings > System > Power). A sleeping PC stops the runs.

## 1. Project folder

Clone the repository to any folder. Below, `<repo>` is that folder.

## 2. Start everything with one command

Open cmd (Start, type `cmd`, press Enter). Paste this and press Enter:

    cd /d "<repo>" && scripts\windows\run_all.bat

Keep the window open. Output goes to `logs\`; the window only shows the step names.

| Step | What it does | Time (estimate) |
|---|---|---|
| 00 setup | Creates the venv in %LOCALAPPDATA%\repcov\venv, installs CUDA PyTorch and packages, checks the GPU | 10 to 20 min |
| 10 data | Builds 9 datasets from GitHub sources, converts 13 Hugging Face datasets, downloads 13 models | 20 to 40 min |
| 20 grid | 3 parallel streams: gpu_scratch, gpu_pretrained, cpu_sparse | phase 1 about 13 h, all about 33 h |
| 30 analysis | Tables and figures from all results | about 5 min |
| 40 timing | Fair timing and energy benchmark: 4 datasets, 11 models, 3 seeds, alone on the idle PC (PROTOCOL.md, section 10) | about 3 to 5 h |

The grid times are estimates from a timing table, not yet measured on your PC.
They can be off by a factor of 2. The logs show a live ETA per stream.
Phase 1 (the core results of the article) runs first in every stream.

## Check progress

In a second cmd window:

    cd /d "<repo>" && scripts\windows\status.bat

It shows runs done per stream and the last log lines. You can also run the analysis on the
results so far at any time (the grid keeps running):

    cd /d "<repo>" && scripts\windows\30_analysis.bat

## Stop and resume

- Press Ctrl+C in the main window. If asked "Terminate batch job (Y/N)?", press Y.
- Paste the step 2 command again to resume. Finished runs are skipped; setup and data steps are fast the second time.

## Masking control (steps 70 and 71)

Run step 70 when the GPU is free. It takes about 1 to 1.5 hours and it can resume after a stop:

    cd /d "<repo>" && scripts\windows\70_masking.bat

A short test of 2 runs first: add `--limit 2` at the end of the command. The decision of PROTOCOL item 12
is written to `analysis\out\masking_decision.md`. Step 71 (`71_masking_frozen.bat`, optional, 1 to 2 hours)
adds the frozen sentence encoders.

## Where the results go

- `results\runs_pc_gpu_scratch.jsonl`, `results\runs_pc_gpu_pretrained.jsonl`, `results\runs_pc_cpu_sparse.jsonl`: one row per run and corruption level.
- `results\cloud\`: optional CPU pilot runs. They are kept apart, so the main analysis uses only PC runs. Analyse them alone with `python -m analysis.run_all --results results\cloud\ --out analysis\out_cloud\`.
- `analysis\out\`: tables, figures and `SUMMARY.md`.
- `logs\`: one log per step and per stream.
- `%LOCALAPPDATA%\repcov\weights\<dataset>\<run_key>\`: the weights of every trained model (local disk, not OneDrive), for weight-space experiments. Torch models: `model.safetensors` (float16); fine-tunes: Hugging Face `save_pretrained` folder; sparse and frozen models: `model.joblib`. Every folder has `run.json` (config, architecture, metrics); word models also have `vocab.json` and `rows.npz` (per row: train count, trained, random). The column `weights_path` in the results rows points to the folder. Expected size: about 80 to 100 GB. Saving stops (the runs continue) when less than 50 GB is free. Set `REPCOV_WEIGHTS` to use another folder or drive.
- `results\masking.jsonl`: the masking control and the natural shift test (one row per run and condition).
- `results\superseded\`: fine-tune rows of rule v1 (fixed 3 epochs). They are not used in the analysis.
- `data\processed\HF_FAILED.md`, `HF_MODELS_FAILED.md`: downloads or conversions that failed.

## If something fails

- "Python was not found": install Python 3.12 with PATH ticked, then paste the command again.
- "PyTorch cannot use the NVIDIA GPU": update the NVIDIA driver, restart Windows, paste the command again.
- A failed dataset or model download does not stop the run; it is listed in the `HF_*FAILED.md` files.
- Other errors: read the end of the log named in the message.
