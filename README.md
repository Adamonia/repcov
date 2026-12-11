# repcov

Representation coverage and the quality of text classifiers.

repcov measures how well a text representation covers a test set before any model is trained.
Coverage is the share of test token occurrences that map to trained units (words, subwords or n-grams).
Units that are not in the training data, or that occur fewer than 5 or 20 times, count as not covered.
The experiments test if coverage predicts the loss of macro-F1 across domains, models and
ways to represent unseen tokens.

## Research questions

1. Dose-response: does lower coverage lower macro-F1 inside each dataset? The causal test replaces
   a share of the test words (0, 10 and 20 %) with pseudo-words and keeps the trained model fixed.
   A control replaces the same positions with real words from datasets of other domains.
2. Unseen units: how do five handlings of unseen tokens change the slope?
   `random_rows`, `unk_untrained`, `unk_trained`, `zero`, `subword_compose`.
3. Architecture: does the number of attention heads (1, 2, 4, 8) change the effect?
4. Prediction: can coverage metrics, measured before training, rank the representations
   of a new dataset (leave-one-dataset-out)?
5. Cost: how much compute does such a choice save, and how much macro-F1 does it lose?

[PROTOCOL.md](PROTOCOL.md) gives the full protocol: data, grid, metrics, results schema and analysis.

## Representations and models

| Family | Representation | Model |
|---|---|---|
| sparse | TF-IDF of words, TF-IDF of character n-grams, word counts | logistic regression, multinomial naive Bayes |
| scratch | words (5 unseen-token handlings), BPE, words with subword composition | mean pooling, KimCNN, Transformer |
| pretrained | general and domain encoders (BERT, RoBERTa, XLM-R, HerBERT, domain BERTs) | fine-tuning |
| frozen | Qwen3-Embedding-0.6B, bge-base-en-v1.5, multilingual-e5-base | logistic regression |

The data comes from 22 datasets in English and Polish: news, reviews, medicine, law, finance,
science, software and patents.

## Repository layout

- `repcov/`: the library. Data loading, tokenisation, vocabularies and unseen-token handlings,
  coverage metrics, models, training, the resumable grid runner (`run.py`), the parallel launcher
  (`launch.py`), weight saving (`weights.py`), the timing benchmark (`bench.py`) and the
  real-word control (`realword.py`, `rescore.py`), the attention analysis of fine-tuned encoders
  (`mechanism.py`) and the deletion and masking control with the natural shift test (`masking.py`).
- `analysis/`: dose-response slopes, mixed model, Friedman and Nemenyi tests with Wilcoxon-Holm,
  attention heads, leave-one-dataset-out prediction, cost, domain specificity, timing, and the
  article tables with a p-value for each change (`article_tables.py`), and the crossover against
  fine-tuned RoBERTa, the forecast test and the real-word control (`crossover.py`), the
  mechanism tables (`mechanism.py`) and the masking control with its decision rule (`masking.py`).
- `data_prep/`: converters from the original sources to one JSONL format (train, dev, test).
- `data/registry.yaml`, `data/REGISTRY.md`: datasets and models with sources, sizes and licenses.
- `configs/`: experiment grids, the plan for the GPU PC, the timing table and the benchmark plan.
- `scripts/windows/`: one-command run on a Windows PC with an NVIDIA GPU.
- `tests/`, `analysis/tests/`: tests that run on a CPU.

## Quick start (CPU)

    pip install -r requirements-cpu.txt
    python -m pytest -q
    python -m pytest analysis/tests -q

## Full run (Windows, NVIDIA GPU)

[README_PC.md](README_PC.md) describes the run. One command runs the setup, the data preparation,
the grid (3 parallel streams), the analysis and the timing benchmark.

## Data

The datasets are not part of the repository. `data_prep/` downloads and converts them to
`data/processed/<name>/{train,dev,test}.jsonl`. The licenses are different for each dataset
(see `data/REGISTRY.md`). Some datasets are for non-commercial use only.

## Outputs

- `results/*.jsonl`: one row per run and test corruption level (schema in PROTOCOL.md, section 7).
  A run is skipped when its `run_key` is already in the file, so a stopped grid can resume.
- `analysis/out/`: tables, figures and `SUMMARY.md`.
- Model weights (`REPCOV_WEIGHTS`, default `%LOCALAPPDATA%\repcov\weights`): safetensors (float16)
  or joblib files with the config, the vocabulary and the training count of each embedding row.
- `results/timing/timing_pc.jsonl`: train and inference time, latency, GPU energy and memory.
- `results/runs_realword.jsonl`: the real-word control (`corruption_kind = real`); the analysis
  never mixes these rows with the grid rows.
- `results/masking.jsonl`: the deletion and masking control and the natural shift test, one row per run
  and condition (PROTOCOL item 12). The decision is written to `analysis/out/masking_decision.md`.

## Status

The experiments run now. An article is in preparation.
