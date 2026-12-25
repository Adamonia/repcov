# repcov

Three dimensions of classification quality: clean accuracy, robustness to unseen words and robustness
to a domain shift.

repcov measures how single design choices of a text representation change each dimension, and why.
Seventeen choices from five representation families are compared on 22 datasets and 40 domain shifts.

## Research questions

1. Clean accuracy: which design choices give the highest macro-F1 on clean text, and at what cost?
2. Unseen words: which choices make a model robust to words that it did not see, and through which path
   does each family lose quality (the unit is ignored, adds noise, or breaks into pieces)?
   Pseudo-words replace 10 or 20 % of the test words. A control uses real words from other domains.
3. Domain shift: which choices make a model robust to a natural shift, and how well does the test with
   unseen words predict this robustness?

The project started with a different question: does the coverage of a test set, measured before training,
predict the quality of a model? That part is still in the code and in the protocol.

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
  The later results come from `review.py` (effective robustness, corpus groups, truncation), `stage_d.py`
  (added pairs, newer encoders, random weights), `tables_21.py` (main tables on all 21 pairs) and
  `realword_by_rep.py` (real words against pseudo-words per representation).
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

The experiments are complete. An article is in preparation.
