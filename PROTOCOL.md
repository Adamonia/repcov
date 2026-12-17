# repcov: experimental protocol

Working title: "Representation coverage predicts the quality of text classifiers: a cross-domain study of untrained input representations".
Thesis link: "The impact of representations of Textual Input Data on the Quality of Classification Models".
Positioning: not "coverage hurts", but "a pre-training coverage score explains how much macro-F1 is lost, how the handling of unseen tokens and the number of heads change that loss, and it ranks representations on a new dataset at lower cost". Closest work: Rust et al. 2021, Lopardo et al. 2026, Land and Bartolo 2024, Lotz et al. 2025, Lochter et al. 2020.

Style rule for all text in this project: Simplified Technical English (short sentences, active verbs in code docs; articles use passive voice, no "we"). No em-dashes.

## 1. Research questions

- RQ1 (dose-response). In each dataset, does lower coverage of the input representation (more test token occurrences mapped to untrained or under-trained units) lower macro-F1? How steep is the slope for each representation family?
- RQ2 (unseen units). How do five ways to represent unseen tokens change this slope: random_rows, unk_untrained, unk_trained, zero, subword_compose?
- RQ3 (architecture). Does the number of attention heads change the effect (generalises the Scalpel result: many heads average the noise of random rows)?
- RQ4 (prediction). Can coverage metrics measured before training rank the representations of an unseen dataset (leave-one-dataset-out)? Baselines: training-set size, fertility and continued-word rate (Rust et al. 2021), Zipf fit.
- RQ5 (cost). How much compute does a choice from the diagnostic save, compared with a full grid, and at what loss of macro-F1 (regret)?

Hypotheses: H1 macro-F1 falls monotonically with under-trained mass u5 for representations trained from scratch; the slope is steepest for random_rows. H2 pretrained encoders have a small slope in u5 but a slope in continued-word rate on domain terms. H3 the gain of zero/unk_trained over random_rows falls with log2(heads). H4 the leave-one-dataset-out ranking has Kendall tau > 0 and beats the baselines.

## 2. Data

Uniform format, one folder per dataset: `data/processed/<name>/{train,dev,test}.jsonl` and `meta.json`.
- Each jsonl line: `{"id": str, "text": str, "label": str}`; optional `"date": "YYYY-MM-DD"`.
- `meta.json`: `name, domain, language, task, n_classes, label_names, source_url, license, citation, split_origin ("official" or "created_seed42"), n_train, n_dev, n_test, notes`.
- Single-label classification only. Drop empty texts. Drop exact duplicate texts inside train (keep the first). Remove exact duplicate texts that occur in train from test and from dev. Drop dev and test rows whose label does not occur in train. Record all counts.
- If no dev split: take 10 % of train, stratified, seed 42. If no test split: 80/10/10 stratified, seed 42.
- Caps: train at most 50 000, dev at most 5 000, test at most 10 000 (stratified subsample, seed 42). Record caps in meta.
- Tier C (cloud, raw GitHub): ohsumed, r8, r52, 20ng, mr (repo yao8839836/text_gcn), pubmed20k_rct (Franck-Dernoncourt/pubmed-rct), medical_abstracts (sebischair/Medical-Abstracts-TC-Corpus), ag_news (mhjabreel/CharCnn_Keras). 20ng, mr, ag_news are general-domain anchors.
- Tier P (PC, Hugging Face): from `data/registry.yaml`. Aim: 15 to 20 datasets in total, with medical, legal, finance, science, software, security and Polish data.
- Tier O (own data, PC): StackOverflow-20 (2025 article), PatchDB commits (SPI chapter), GitHub issues (SLM article). Added when the raw text is available.

## 3. Representations, unseen-token handling, models

Word tokenizer (all word-level parts): lowercase, `re.findall(r"\w+|[^\w\s]", text)`. Max length 256 units for neural models; record truncation rate.

| id | representation | model(s) | handling |
|---|---|---|---|
| S1 | TF-IDF word 1-2 gram (min_df=2, max 200 000 most frequent features, sublinear tf) | logistic regression (C in {0.1,1,10} on dev) | none (unseen features ignored) |
| S2 | TF-IDF char_wb 3-5 gram (min_df=2, max 200 000 features) | logistic regression | none |
| S3 | word counts | multinomial NB (alpha in {0.1,1} on dev) | none |
| E1 | word embeddings d=128, trained from scratch | pool: mean pooling + dropout 0.2 + linear | random_rows, unk_untrained, unk_trained, zero |
| E2 | word + hashed char 3-6 grams (2^18 buckets), fastText style | pool | subword_compose |
| E3 | word embeddings d=128 | CNN (Kim 2014: widths 3,4,5 x 100 filters, max pool) | random_rows, unk_trained, zero |
| E4 | word embeddings d=128 | Transformer encoder: 2 layers, d_ff 256, heads in {1,2,4,8}, learned [CLS], learned positions | random_rows, unk_trained, zero |
| B1 | byte-level BPE trained on the train split, vocab in {1000, 8000, 32000} | pool and Transformer (4 heads) | none (no OOV; rare merges are under-trained) |
| P1 | pretrained encoders, fine-tuned (PC only): bert-base-uncased, roberta-base, one domain encoder per domain (ids verified in registry) | fine-tune, lr 2e-5, batch 32, up to 10 epochs with early stopping on dev macro-F1 (patience 2; rule v2 from 25 Nov 2026, after the first PC runs with a fixed 3 epochs showed the best epoch at the last epoch in nearly every run), fp16 | pretrained |
| P2 | frozen sentence embeddings (PC only): ids verified in registry (for example a Qwen3 embedding model and a BGE/E5 model) | logistic regression on embeddings | pretrained |

Unseen-token handling (word level):
- random_rows: vocabulary from train+dev+test text (transductive; labels not used; this copies the common practice of fitting a tokenizer on all text, as in PatchRNN). Rows of tokens absent from train never get a gradient and keep their random start values.
- unk_untrained: vocabulary from train (min count 1). Unseen test tokens map to UNK. UNK never occurs in training, so its row stays random.
- unk_trained: vocabulary from train tokens with count >= 2. Train tokens with count 1 map to UNK, so UNK is trained. Unseen test tokens map to UNK.
- zero: vocabulary from train (min count 1). Unseen test tokens map to a ZERO id. Its row is fixed at 0 (no gradient). The position stays in the sequence.
- subword_compose: word vector = mean of hashed char n-gram vectors, plus the word vector if the word is in the train vocabulary.

Training rules (all scratch models): AdamW, lr 1e-2 for pool, 3e-3 for CNN, 1e-3 for Transformer (pool lr from a dev check on r8; CNN and Transformer lr from a calibration block on r8 and ohsumed, lr in {1e-3, 3e-3}, both inits, chosen by dev macro-F1: CNN 3e-3 won 4 of 4 cells; Transformer 1e-3 had the higher mean dev macro-F1 over the 4 cells, 0.639 vs 0.614 (1e-3 won both cells with init 1.0, 3e-3 won both with init 0.02 by small margins); calibration rows are reported apart), batch 64, weight decay 0 on the embedding matrix (weight decay would move untrained rows toward 0 and destroy the treatment), max epochs = min(40, max(base, ceil(1500 / steps per epoch))) with base pool 10 / CNN 8 / Transformer 8 (so small training fractions still get at least 1500 updates), early stopping on dev macro-F1 with patience 3, keep best epoch. The KimCNN masks padding. Embedding init: emb_init_std in {1.0, 0.02} is a MAIN axis for all word-level scratch models (1.0 = PyTorch default; 0.02 = BERT-style small init). Both go in the main text, so random_rows is not a straw man. AMP on CUDA only.

## 4. Interventions (causal, inside each dataset)

- I1 training fraction f in {0.1, 0.25, 0.5, 1.0}: stratified subsample of train, seed dependent. Dev and test do not change.
- I2 word vocabulary cap V in {2000, 10000, all} (most frequent train words), word-level models only, handlings unk_trained and zero (random_rows with a cap is not defined).
- I3 test corruption rho in {0, 0.1, 0.2}: replace a fraction rho of whitespace-separated test words with new pseudo-words (random lowercase strings of length 5 to 10, not in any split). Deterministic per (seed, doc id). The model is trained once and evaluated on each rho.
- Seeds: 0, 1, 2 (PC: add 3, 4 if time permits).

## 5. Coverage metrics (measured before training)

For one representation tokenizer tau and train counts c(u) of unit u (train split of the run only, after the train-fraction subsample). For neural models all counts and metrics use only the units the model sees (the first 256 units of each document); sparse models use whole documents:
- oov_rate: share of test unit occurrences with c(u) = 0 (or mapped to UNK/ZERO).
- under5_rate, under20_rate: share of test unit occurrences with c(u) < 5 or < 20 (includes c = 0).
- type_oov_rate: share of test unit types with c(u) = 0.
- random_mass: share of test unit occurrences that map to a row that never got a gradient (random_rows: unseen types; unk_untrained: all OOV; other handlings: 0).
- fertility: mean units per word (test), computed on alphabetic words only (tokens with at least one letter).
- cont_word_rate: share of alphabetic test words split into 2 or more units (Rust et al. 2021). Single-token retention rate = 1 - cont_word_rate.
- trunc_rate: share of test documents longer than max length.
- jsd_train_test: Jensen-Shannon divergence of unit distributions, train vs test.
- Dataset level: domain_specificity = share of alphabetic test word tokens not in `wordfreq.top_n_list(lang, 50000)`; zipf_alpha = slope of the log-rank vs log-frequency fit on train words.
For sparse models the unit is the n-gram; a test n-gram is covered when it is in the fitted feature set (df >= 2 and within the 200 000 cap). Counts use 2^22 hash buckets (bounded memory).

## 6. Outcome and cost

Primary: macro-F1 on test, averaged over the classes present in the test labels. Secondary: accuracy, dev macro-F1. Cost: train_time_s, infer_time_s, n_params, peak_mem_mb, device. One result row per (run, rho).

## 7. Results schema (`results/*.jsonl`, append only, resumable)

`run_key` (sha1 of the canonical config without rho, including CODE_VERSION, so a version bump reruns everything), `dataset, domain, language, n_train_used, n_classes, rep_family (sparse|scratch|bpe|pretrained|frozen), rep, model, handling, heads, layers, vocab_cap, bpe_vocab, train_frac, seed, emb_init_std, lr, corruption, macro_f1, dev_macro_f1, accuracy, train_time_s, infer_time_s, n_params, n_params_trainable_seen, peak_mem_mb, device, best_epoch, epochs_run, oov_rate, under5_rate, under20_rate, type_oov_rate, random_mass, fertility, cont_word_rate, trunc_rate, jsd_train_test, domain_specificity, zipf_alpha, ft_rule, weights_path, weights_mb, code_version, timestamp, config_json`.
`ft_rule` is the fine-tuning rule (fine-tune rows only). `weights_path` is the folder of the saved model weights (REPCOV_WEIGHTS, default `%LOCALAPPDATA%\repcov\weights\<dataset>\<run_key>`), or empty if they were not saved. The weights are saved after training and before evaluation (word models: before the test-time rows are added). Saving does not change `run_key` and is not part of `train_time_s`.
A run is skipped when its run_key is already in the output file.

## 8. Analysis

1. Dose-response per dataset and representation family: macro-F1 vs u5 (and random_mass) over I1-I3. Report slopes with 95 % bootstrap CI.
   Added 28 Nov 2026, after the first analysis of the full grid: corruption does not move u5 for BPE (median change 0.0002 at rho 0.2), because a pseudo-word is cut into known pieces. BPE is therefore analysed on fertility (pieces per word), in line with H2. Fertility slopes are also reported for the pretrained and frozen families. A run is left out of a slope when its axis moves less than 0.005 (u5) or 0.01 (fertility) over the corruption levels.
2. Mixed-effects model (statsmodels MixedLM): dF1 ~ u5 * handling + rep_family + (1 + u5 | dataset). dF1 = macro-F1 minus the dataset reference (S1, f=1, rho=0, mean over seeds).
3. Ranks across datasets: Friedman test + Nemenyi post-hoc, critical-difference diagram (Demsar, JMLR 7, 2006), plus pairwise Wilcoxon signed-rank tests with Holm correction (Benavoli et al. 2016).
4. Heads: gain(zero or unk_trained vs random_rows) vs log2(heads), with seed-level CIs.
5. Prediction (RQ4): leave-one-dataset-out regression of dF1 on coverage metrics; Kendall tau between predicted and true ranking; regret = best F1 minus F1 of the predicted choice; compare with baselines.
6. Cost (RQ5): GPU-hours of the full grid vs the diagnostic choice.
7. Interaction: slope vs domain_specificity.
8. Added 29 Nov 2026, for the article: every reported change or difference gets a two-sided p-value (analysis/article_tables.py). Cell slopes: bootstrap p from the same 2,000 resamples as the 95 % interval. Comparisons over datasets: Wilcoxon signed-rank test, paired by dataset, Holm correction inside each table; three or more groups: Friedman test. Mixed model: z-test of the group slope or difference. Heads: one-sample t-test over (dataset, seed); trend: t-test of the OLS slope. Prediction: Kendall test of tau = 0 per dataset. Timing: Wilcoxon signed-rank test paired by dataset and seed. No estimate changed.
9. Added 29 Nov 2026, after a rerun on the PC: the ridge penalty for RQ4 is chosen by the exact leave-one-out error (closed form, analysis/predict.py), relative near-ties below 1e-9 go to the larger penalty, and predictions are rounded to 12 decimals. Before this change, RidgeCV in scikit-learn 1.7.2 (PC) and 1.9.1 (cloud) ordered tied setups differently, so some baseline results differed in the third decimal. The PC and the cloud now give the same tables.
10. Added 30 Nov 2026, after the main analysis: (a) crossover (analysis/crossover.py): ten fixed setups against fine-tuned RoBERTa at each corruption level, full training set, mean over seeds, 20 datasets; Wilcoxon signed-rank test paired by dataset, Holm correction over setups per level; the loss from rho = 0 to 0.2 is also tested against the loss of RoBERTa. (b) Forecast of the loss: leave one dataset out; forecast = median per-run slope of the setup group on the other datasets x the change of coverage of the run; baseline = median loss of the group; mean absolute error per dataset, Wilcoxon over datasets. (c) Real-word control I3R (repcov/realword.py, repcov/rescore.py): the same positions as I3 are replaced with real words from the training texts of other-domain datasets of the same language (letters only, 4 to 20 characters, at least 5 donor occurrences, at least half in lowercase, Zipf frequency 1 to 4 in wordfreq, absent from every split of the target). The word lists are stored in data/realword/. Saved weights are loaded (scratch, BPE, fine-tuned); sparse and frozen models are trained again with the same config and seed. Subset: full training set, no cap, one run per cell (dataset, family, representation, model, handling, init, heads, BPE vocabulary), chosen with a fixed seed. The rho = 0 score must reproduce the original run. Real-word rows have corruption_kind = real and are never mixed with the grid rows.
11. Added 1 Dec 2026, after the real-word control: mechanism of the loss in fine-tuned encoders (repcov/mechanism.py, analysis/mechanism.py). For the 60 fine-tuned runs of the real-word control, up to 2,000 test documents (seeded sample) are scored at rho = 0.2 in four versions with the I3 positions: pseudo-words, real words, real words that the tokeniser keeps as one piece, real words with three or more pieces. Measures: macro-F1 loss against the clean text, share of changed predictions, cosine distance of the final [CLS] vector, [CLS] attention of the last layer on the inserted pieces (mean over heads), and this attention divided by the share of inserted pieces. Tests: Wilcoxon signed-rank test paired by dataset, Holm correction over the six measures of each comparison.
12. Added 9 Dec 2026, before the runs: deletion and masking control and natural shift test (repcov/masking.py, analysis/masking.py, data_prep/polemo2_out.py). Question: does the loss of fine-tuned encoders come from the lost words or from the inserted words, and does a mask on unseen words give the quality back without training? (a) Corrupt experiment: the runs of item 10 (c) of the fine-tuned and BPE families (frozen runs are optional) and the seeded sample of item 11 (up to 2,000 test documents). Nine conditions: the clean text, the I3 text (pseudo-words), the I3R text (real words) and the text without the words at the I3 positions (delete), each without a mask; the I3 and I3R texts with the inserted words masked (oracle); the clean, I3 and I3R texts with every unseen word masked (no oracle). A word is a whitespace token. It is unseen when one of its word units with a letter does not occur in the training texts. Punctuation and numbers are never masked. A mask removes the units of a word from the input: attention mask 0 on its pieces (fine-tuned and frozen encoders; the positions do not change), its pieces dropped (BPE models), the word deleted (sparse models). No model is trained again, except sparse models and the logistic regression on frozen embeddings. (b) Shift experiment: KLEJ PolEmo 2.0-OUT (test set of product and school reviews; its training set is the PolEmo 2.0-IN training set). All polemo2_in runs on the full training set (fine-tuned, frozen, BPE, sparse) are scored on the in-domain and the out-of-domain test set, without and with the unseen mask. (c) Decision rule, fixed before the runs. Values per dataset are the means over its fine-tuned runs. G = macro-F1 with the unseen mask minus macro-F1 without it, on the I3 text (pseudo) and on the I3R text (real). C = clean macro-F1 without the mask minus clean macro-F1 with it. E = loss of the fine-tuned runs (clean minus corrupted) minus loss of TF-IDF of words + LR (grid rows for I3, item 10 (c) rows for I3R). R = mean G / mean E over datasets. Wilcoxon signed-rank test over datasets for G (pseudo), G (real) and C, Holm correction over the three. GO (a method article): R (pseudo) >= 0.5, R (real) >= 0.25, both G above zero with p < 0.05, and mean C <= 0.01. STOP (no method article): R (pseudo) < 0.25 or mean C > 0.02. Otherwise the shift experiment decides: GO only if the unseen mask raises the mean out-of-domain macro-F1 of the fine-tuned runs and lowers their mean in-domain macro-F1 by at most 0.01. Also reported, for every family: the oracle gain, the loss after deletion and the insertion effect (macro-F1 after deletion minus macro-F1 after replacement).
- Result of item 12 (17 Dec 2026): STOP. R (pseudo) = 0.41, R (real) = 0.68, C = 0.005; in the shift experiment the unseen mask lowered the out-of-domain macro-F1 of the fine-tuned runs (-0.022). No method article is written on the mask.
13. Added 17 Dec 2026, before the runs: weight-space kill test (repcov/zoo.py; repcov/rescore.py --kind fresh). Question: do the saved weights tell which seed of a configuration is more robust to pseudo-words, beyond its clean score? (a) Zoo: every scratch word model with saved weights (2,925 models: CNN, pool, transformer). The BPE and fine-tuned models (708) are rescored only after a GO, because their fresh scores take about 9 hours. Configuration = all settings except the seed. Only configurations with two or more seeds are used. (b) Label: one fresh pseudo-word draw (the I3 corruption with seed 1000 for every model, rho = 0.2) on the full test set, so all seeds of a configuration are compared on the same texts; loss = clean macro-F1 minus macro-F1 on the fresh draw. The original draw is not used as a label, because its scores were known before this test; it is reported as a reference. (c) Features: statistics of the weights pooled by role (embedding, hidden, output): mean, standard deviation, mean absolute value, kurtosis, share below 1e-4, quantiles 1 to 99 %, embedding row norms, top singular value of the output layer. Labels, features and baselines are centred per configuration, so only the differences between seeds are predicted. (d) Test: ridge regression (penalty by internal cross-validation), leave one dataset out; Spearman correlation of prediction and label in the held-out dataset. Baselines: clean macro-F1, and clean plus dev macro-F1. Decision rule, fixed before the runs: GO (an article on weight-space prediction of robustness) if the weights reach a mean Spearman >= 0.2 over datasets with p < 0.05 (Wilcoxon signed-rank test, greater than 0) and the weights added to clean plus dev macro-F1 raise the Spearman with p < 0.05 (paired Wilcoxon over datasets). Otherwise STOP.
- Result of item 13 (17 Dec 2026): STOP. 2,925 scratch models, 976 configurations. The old draw predicts the seed differences of the fresh draw (mean Spearman 0.63), but the weight statistics do not (0.06; clean plus dev macro-F1: 0.27; weights added to them: 0.20).
14. Added 17 Dec 2026, before the run: recommender kill test (analysis/recommend.py). Question: do cheap dataset statistics tell which representation to use? (a) Scenario = (dataset, rho) on the full training set, no cap: 22 datasets x 3 levels. Candidates = every setup with runs on all 22 datasets (mean macro-F1 over seeds; all fine-tuned encoders are one candidate, the encoder of the dataset). (b) Features, known before any training: log training size, number of classes, language, and from the word vocabulary of the training texts: OOV rate, share of words with fewer than 5 training occurrences, type OOV rate, truncation rate, JSD of train and test, domain specificity (missing for devign_defect: the median of the training datasets), Zipf alpha, and rho. (c) For each candidate, ridge regression (penalty by internal cross-validation) predicts its macro-F1 minus the macro-F1 of the fine-tuned encoder; the recommendation is the candidate with the highest prediction. Leave one dataset out. Regret = best macro-F1 of the scenario minus macro-F1 of the chosen setup. Baseline = the setup with the best mean macro-F1 on the training datasets. Decision rule, fixed before the run: GO (a recommender article) if the mean regret per dataset is lower than the baseline regret by at least 25 % and the Wilcoxon signed-rank test over the 22 datasets (greater) gives p < 0.05. Otherwise STOP.

## 9. Validity rules

- Never fit any vocabulary, TF-IDF, BPE, scaler or hyper-parameter on test data, except the declared transductive random_rows vocabulary (text only, no labels).
- Model selection on dev only. Test is used once per run.
- Record every failed run with the error text; do not drop failures silently.
- Report all runs, including negative results.
- Superseded fine-tune rows (rule v1, 3 epochs) are kept in results/superseded/ and are excluded from all analyses.

## 10. Timing benchmark

The timing and energy benchmark (repcov/bench.py, configs/bench_pc.yaml) is run after the grid, alone, on an idle PC. The rules are listed here.

1. One process runs all measurements one after the other. At the start, the GPU utilisation must be below 10 % for 5 s (NVML). Otherwise the run waits (up to 10 min) and a warning is recorded.
2. The thread count is fixed for all model families: torch.set_num_threads(8). The OMP, MKL and OPENBLAS thread counts (8) are set by the .bat file.
3. An untimed warm-up is run once per (dataset, family) before the timed repetitions. The load time of a HF model is measured, but it is reported separately (model_load_s) and is not part of the train time.
4. The train time runs from the raw training texts to a fitted model. Tokenisation, vectorisation, vocabulary and BPE training, and embedding computation are included (frozen models: embeddings are computed fresh, the cache is off). Disk loading, coverage metrics and corruption variants are excluded. The early-stopping rules of the grid are used. The epochs run and the time per epoch are reported.
5. Inference runs from raw test texts to labels on the same fixed test subset for every model (the first 2000 test documents after a seeded shuffle, fewer if the test set is smaller). The batch size is 64 (sparse models: one matrix). Latency is measured with 200 single-document predictions, and p50 and p95 are reported.
6. torch.cuda.synchronize() is called before every timestamp on CUDA.
7. GPU energy is taken from the NVML total-energy counter (start and end of the train phase and of the inference phase). The GPU idle power is measured for 10 s at the start, and the energy above idle is reported. CPU energy is not measured on Windows. The process CPU time is reported instead. If NVML is missing, the energy fields are null.
8. The run order is randomised with a fixed seed. GPU temperature and SM clock are recorded at the start and at the end of every run.
9. The seeds 0, 1 and 2 are run. Every repetition is one row, and medians are taken in the analysis.
10. macro-F1 (on the test subset), the number of parameters, the peak VRAM and the peak RAM are recorded.
11. The benchmark is resumable. Rows that are already in the output file are skipped, and rows are appended atomically.
- Run log: the benchmark ran in two sessions. 81 repetitions ran on 27-28 Nov 2026 until an unplanned power-off at 02:57. The other 51 ran after a restart at 03:00 in a new process, with new warm-up runs. The same rules applied in both sessions. The second session was about 10 % faster. Session-1 values are scaled by one factor per metric: the median ratio of session 2 to session 1 over the (dataset, setup) pairs measured in both sessions (analysis/timing.py, timing_session_factors.csv). The raw values are kept in the result rows.
- Run log, run 2: the full benchmark ran again in one session on 28-29 Nov 2026 (132 repetitions in 4.9 hours, scripts/windows/41_timing_rerun.bat, results/timing/timing_pc_run2.jsonl). Run 2 is the primary result, with no correction. The session correction did not bring run 1 closer to run 2 (median difference in training time 9 % with the correction and 5 % without it), so run 1 is reported only as a check (analysis/timing.py, timing_run_check.csv).
