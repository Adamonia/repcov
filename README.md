# repcov

Code of the article "Three dimensions of classification quality: how the design of a text representation
affects clean accuracy, robustness to unseen words and robustness to domain shift".

The study compares 17 single design choices of five representation families (sparse, word, BPE, frozen and
fine-tuned encoders). Each choice is tested on three dimensions:

| Dimension | Test | Data |
|---|---|---|
| Clean accuracy | macro-F1 on the test set | 22 datasets |
| Robustness to unseen words | 20 % of the test words are replaced with pseudo-words or real words | 22 datasets |
| Robustness to a domain shift | training on one domain, test on another | 21 pairs, 40 directed shifts; 24 new pairs for confirmation |

## Install

Python 3.10 or later.

    git clone https://github.com/Adamonia/repcov
    cd repcov
    pip install -r requirements.txt

For training, install PyTorch with CUDA first (https://pytorch.org).

## Reproduce

The full study trains more than 13,000 models. One RTX 4090 needs several days.

    python reproduce.py train
    python reproduce.py tables --results runs

The steps can also run one by one. A stopped step continues when the same command is given again.

| Command | Gives | Article |
|---|---|---|
| `python reproduce.py data models` | datasets, domain pairs, pretrained models | Tables 2 to 4 |
| `python reproduce.py grid` | clean text and unseen words, 7,484 models | Tables 5, 7, 8; Figures 3 to 5 |
| `python reproduce.py shift` | domain shift, 4,560 models | Tables 5, 10, 11 |
| `python reproduce.py scale` | BPE and subword models at the initial scale 0.02, 930 models | Tables 5 to 8, 10, C2 |
| `python reproduce.py real-words attention deletion` | tests on the saved models of the grid | Tables 7, 9; Section 5.3 |
| `python reproduce.py newer-models` | newer encoders, random weights | Table 11 |
| `python reproduce.py new-pairs` | confirmation on 24 new domain pairs | Table 12, Appendix F |
| `python reproduce.py timing` | time, speed and energy (idle PC) | Table 6 |
| `python reproduce.py tables --results runs` | all tables and figures, in `output/` | Tables 5 to 12, C1, C2; Figures 3 to 5 |

Before a long run, the tests check the installation: `python -m pytest -q` (CPU, about 2 minutes).

## Files

    reproduce.py    the only script that must be started
    configs/        what is trained: one file per experiment
    data/           list of the datasets and models, with sources and licenses
    data_prep/      download and conversion of the data
    repcov/         library: tokenisation, vocabularies, corruption, models, training, runner
    analysis/       tables.py has one function per table; figures.py; new_pairs.py
    tests/

## Data

The datasets are public but not part of this repository, because their licenses differ (`data/REGISTRY.md`).
Some allow only non-commercial use. One dataset, `so20`, comes from
[an earlier study](https://github.com/Adamonia/The-Impact-of-Alternative-Representations-of-Textual-Data-on-the-Quality-of-Classification-Models):
the ZIP file in its archive goes to `data/raw/so20_check_7z/` (see `data_prep/so20.py`).

## Earlier work

The branch [`archive/full-study`](https://github.com/Adamonia/repcov/tree/archive/full-study) keeps the
complete state before this version: the study protocol (`PROTOCOL.md`), the Windows scripts and the analyses
of Appendix E (choice before training, dataset statistics, model weights, mask on unseen words).

## License

MIT (code). The datasets and pretrained models keep their own licenses.
