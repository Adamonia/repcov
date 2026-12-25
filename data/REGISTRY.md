# repcov registry

Source of truth: `data/registry.yaml`. Verified on 2026-11-25 with WebFetch of Hugging Face pages, the HF API and datasets-server. Sizes are HF split sizes before the protocol filters and caps.

## Datasets from Hugging Face (13)

| name | hf_id (config) | classes | train / dev / test | lang | domain | dates | license | single-label handling |
|---|---|---|---|---|---|---|---|---|
| patent_abstracts | ccdv/patent-classification (abstract) | 9 | 25000 / 5000 / 5000 | en | patents | no | not on card; upstream BigPatent CC BY 4.0 | native |
| lex_scotus | coastalcph/lex_glue (scotus) | 13 | 5000 / 1400 / 1400 | en | legal | no | CC BY 4.0 | native |
| lex_ledgar | coastalcph/lex_glue (ledgar) | 100 | 60000 / 10000 / 10000 | en | legal | no | CC BY 4.0 | native |
| fin_tweets_topic | zeroshot/twitter-financial-news-topic | 20 | 16990 / 10 % train / 4117 | en | finance | no | MIT | native; HF validation used as test |
| fin_tweets_sentiment | zeroshot/twitter-financial-news-sentiment | 3 | 9543 / 10 % train / 2388 | en | finance | no | MIT | native; HF validation used as test |
| arxiv_abstracts_single | TimSchopf/arxiv_categories (default) | up to ~130 | 163168 / 20396 / 20397 before filter | en | scientific | yes (creation_date) | MIT | multi-label source: keep rows with exactly 1 category (69 % of train) |
| so_quality | NickyNicky/60k-stack-overflow-questions-with-quality-rate | 3 | 45000 total, split 80/10/10 or by date | en | software | yes (CreationDate) | none on mirror; upstream MIT | native |
| devign_defect | google/code_x_glue_cc_defect_detection | 2 | 21854 / 2732 / 2732 | C code | software, security | no | C-UDA | native |
| cve_cwe | exploitintel/cve-cwe-consensus | ~117 to 127 | 50074 / 11052 / 10514 before filter | en | cybersecurity | no | CC BY 4.0 | multi-label source: keep rows with one CWE (~86 %) |
| health_fact | ImperialCollegeLondon/health_fact (parquet branch) | 4 | 9832 / 1225 / 1235 | en | biomedical, public health | yes (date_published) | MIT | native |
| drug_reviews | lewtun/drug-reviews | 20 (top conditions) | 161297 / 10 % train / 53766 | en | patient and drug text | yes (date) | CC BY 4.0 (UCI) | label = condition, top 20 |
| polemo2_in | allegro/klej-polemo2-in | 4 | 5783 / 723 / 722 | pl | consumer reviews (general) | no | CC BY-NC-SA 4.0 | native |
| abusive_clauses_pl | laugustyniak/abusive-clauses-pl (parquet branch) | 2 | 4284 / 1519 / 3453 | pl | legal | no | CC BY-NC-SA 4.0 | native |

Datasets with dates (4): arxiv_abstracts_single, so_quality, health_fact, drug_reviews. Use them for the temporal study.

Papers (details in the yaml): LexGLUE (ACL 2022, 2022.acl-long.297); BIGPATENT (ACL 2019, P19-1212); Schopf et al. (ICNLSP 2024, 2024.icnlsp-1.21); Annamoradnejad et al. (Information Sciences 2022, doi 10.1016/j.ins.2022.03.085); Devign (NeurIPS 2019); Kotonya and Toni (EMNLP 2020, 2020.emnlp-main.623); UCI Drug Reviews (doi 10.24432/C5SK5S); PolEmo 2.0 (CoNLL 2019, doi 10.18653/v1/K19-1092); LEPISZCZE (NeurIPS 2022 Datasets and Benchmarks). The two finance tweet sets and cve_cwe have no paper.

## Models (13)

| name | hf_id | kind | domain | params | max_len | pooling or prompt | license |
|---|---|---|---|---|---|---|---|
| bert_base_uncased | google-bert/bert-base-uncased | encoder | general en | 110.1M (seen) | 512 | CLS + head | apache-2.0 |
| roberta_base | FacebookAI/roberta-base | encoder | general en | 124.7M (seen) | 512 | `<s>` + head | mit |
| xlm_roberta_base | FacebookAI/xlm-roberta-base | encoder | multilingual, Polish | 278.9M (seen) | 512 | `<s>` + head | mit |
| biomedbert | microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext | encoder | biomedical | ~110M (est) | 512 | CLS + head | mit |
| legal_bert | nlpaueb/legal-bert-base-uncased | encoder | legal | ~110M (est) | 512 | CLS + head | cc-by-sa-4.0 |
| scibert | allenai/scibert_scivocab_uncased | encoder | scientific | ~110M (est) | 512 | CLS + head | not shown on HF (unverified) |
| codebert | microsoft/codebert-base | encoder | code | ~125M (est) | 512 | `<s>` + head | not shown on HF (unverified) |
| herbert_base_cased | allegro/herbert-base-cased | encoder | Polish | ~124M (est) | 512 | `<s>` + head | cc-by-4.0 |
| sec_bert_base | nlpaueb/sec-bert-base | encoder | finance (SEC 10-K) | 110M (card) | 512 | CLS + head | cc-by-sa-4.0 |
| finbert_pretrain | yiyanghkust/finbert-pretrain | encoder | finance | ~110M (est) | 512 | CLS + head | not stated (unverified) |
| qwen3_embedding_0_6b | Qwen/Qwen3-Embedding-0.6B | embedding | general multilingual | 595.8M (seen) | 32768 (use 256) | last-token, left padding, L2; no prompt for documents; transformers >= 4.51 | apache-2.0 |
| bge_base_en_v1_5 | BAAI/bge-base-en-v1.5 | embedding | general en | ~109M (est) | 512 | CLS, L2; no instruction for documents | mit |
| multilingual_e5_base | intfloat/multilingual-e5-base | embedding | multilingual, Polish | ~278M (est) | 512 | mean pooling, L2; prefix "query: " | mit |

All three embedding models fit 24 GB at batch 64 and length 256 (Qwen3 about 1.2 GB in fp16). Four domain encoders (biomedbert, legal_bert, scibert, herbert_base_cased) and the two finance encoders ship only `pytorch_model.bin` (no safetensors): loading needs torch >= 2.6 with recent transformers. ProsusAI/finbert is not used (sentiment fine-tune). Domain encoder per dataset: biomedbert for health_fact and drug_reviews; legal_bert for lex_scotus and lex_ledgar; sec_bert_base for finance sets and lex_ledgar; scibert for arxiv_abstracts_single; codebert for devign_defect; herbert_base_cased and xlm_roberta_base for polemo2_in and abusive_clauses_pl.

## Domain coverage gaps and risks

Gaps
- No clinical notes. MIMIC is excluded. MTSamples mirrors (rungalileo/medical_transcription_40) have no license on the HF page, so they were rejected. The biomedical set is public-health fact-checks and patient drug reviews.
- No GitHub issue or commit classification set with a clear license on the Hub (searches found only unlabeled or multi-label or license-less sets). Software is covered by so_quality and devign_defect. Tier O (own data) should fill this.
- Polish has no medical set. PolEmo2 contains medical reviews, but mixed with hotels, products and school. Polish legal (abusive clauses) is the specialized Polish domain. PL-MTEB/scifield was rejected: no card, labels unknown.
- Scientific has one set (arxiv_abstracts_single). ccdv/arxiv-classification was dropped (full texts over 4k tokens, no license on the card).
- Only 4 of 13 sets have dates. Only arxiv, so_quality, health_fact and drug_reviews support a temporal study.

Risks
- License text missing on the HF card for patent_abstracts, so_quality, drug_reviews, scibert, codebert, finbert_pretrain. The upstream licenses are given in the yaml where seen. Cite the upstream source in the article.
- Non-commercial licenses (CC BY-NC-SA 4.0): polemo2_in and abusive_clauses_pl. Fine for research, not for redistribution of derived data. Do not publish the processed files.
- Script repos: health_fact and abusive_clauses_pl have loading scripts. Use `revision="refs/convert/parquet"` (the tree was seen for both) or read the CSVs. Check the parquet split sizes on first download (health_fact validation is 1,225 or 1,221).
- Sizes from the finance tweet cards (9,938 and 2,486) differ from datasets-server (9,543 and 2,388). The yaml uses datasets-server numbers.
- Multi-label sources (arxiv_abstracts_single, cve_cwe) need the filters in the yaml. The filtered class counts are not known until conversion. cve_cwe train is capped at 1500 per class by its authors, so train and test class mixes differ.
- lex_scotus has about 40k characters per document: almost all text is truncated at 256 units. Report trunc_rate and expect weak coverage effects there.
- so_quality is a third-party mirror with train only (45,000 of 60,000). The Body column has HTML.
- Many classes (lex_ledgar 100, cve_cwe about 120, arxiv about 130): macro-F1 is noisy for rare classes. Consider a minimum class size at conversion.
- The two finance tweet sets share a source, so texts may overlap.
- devign_defect is source code, not English or Polish text. It breaks the protocol language rule. Keep it only if code is accepted as a domain.
- Model sizes marked "est" were not read from a page. Params marked "seen" came from the HF API.

## Known split shifts (found on the PC, 26 Nov 2026)

- abusive_clauses_pl: the official validation split (used as dev) has another class ratio. Abusive clauses: train 45 %, dev 70 %, test 32 %. Dev macro-F1 is 0.15 to 0.20 lower than test macro-F1 for every model family (sparse, frozen, fine-tune). Model selection (early stopping, C) uses this dev split for all families in the same way, so the comparison stays fair. The article must report the shift in the data section.
