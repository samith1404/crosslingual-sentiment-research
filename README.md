# Explaining Cross-Lingual Sentiment Prediction in Code-Mixed Text

## 1. Project Overview

Code-mixed social media text combines two or more languages within a single utterance, frequently written in transliterated Roman script alongside informal spelling and emoji. Standard sentiment classifiers achieve competitive headline accuracy on code-mixed benchmarks, yet headline metrics alone do not reveal which tokens or languages drive model decisions.

This repository contains the reproducible research artefact for an MSc in Data Analytics Research Practicum at the National College of Ireland. It evaluates classical machine learning models against fine-tuned multilingual transformers across three official code-mixed sentiment benchmarks—Hindi–English (SentiMix), Tamil–English (DravidianCodeMix) and Malayalam–English (DravidianCodeMix)—and audits model behaviour on SentiMix using word-level SHAP explanations, analytical Linear SVM feature attributions, cross-model Jaccard overlap, language-level attribution shares with 95% bootstrap confidence intervals, and counterfactual word-deletion faithfulness testing.

## 2. Research Objectives

- Benchmark four classical TF-IDF classifiers (Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest) against a majority-class baseline on official train, development and test splits across three code-mixed language pairs.
- Fine-tune three multilingual transformer architectures (`xlm-roberta-base`, `microsoft/mdeberta-v3-base` and `bert-base-multilingual-cased`) on GPU and quantify performance gains using 1,000-resample paired bootstrap significance testing.
- Explain and compare word-level sentiment drivers between the best classical model (Linear SVM) and best transformer (`xlm-roberta-base`) on a stratified 300-tweet SentiMix test sample using aligned CoNLL language tags.
- Test whether models rely disproportionately on Hindi or English tokens across sentiment classes and verify explanation faithfulness against a random word-deletion control.

## 3. Research Questions

1. **RQ1 (Model Performance):** To what extent do fine-tuned multilingual transformers (`XLM-RoBERTa`, `mDeBERTa-v3` and `mBERT`) outperform tuned classical TF-IDF classifiers on official code-mixed sentiment benchmarks in Hindi–English, Tamil–English and Malayalam–English?
2. **RQ2 (Cross-Model Explanation Agreement):** How closely do the top word-level sentiment drivers of `XLM-RoBERTa` and `Linear SVM` align across negative, neutral and positive predictions?
3. **RQ3 (Language-Level Attribution & Faithfulness):** Do classifiers assign a disproportionate share of attribution mass to Hindi or English tokens relative to their corpus frequency, and are top-ranked SHAP tokens measurably faithful under counterfactual word deletion?

## 4. Datasets

All primary benchmark experiments use official, publicly released train, development and test splits without re-splitting or data leakage:

| Dataset | Source & Platform | Total Items | Official Splits Used | Classes | Avg Words / Item | % Native Script | % With Emoji |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **SentiMix Hinglish** | SemEval-2020 Task 9 (Twitter; Patwa et al., 2020) | 20,000 | 14,000 train / 3,000 dev / 3,000 test | 3 (`positive`, `neutral`, `negative`) | 26.11 | 0.64% | 18.89% |
| **DravidianCodeMix Tamil–English** | Chakravarthi et al. (2022) (YouTube) | 41,933 | 33,533 train / 4,209 dev / 4,191 test | 4 (`Positive`, `Negative`, `Mixed_feelings`, `unknown_state`) | 10.42 | 19.94% | 4.56% |
| **DravidianCodeMix Malayalam–English** | Chakravarthi et al. (2022) (YouTube) | 18,171 | 14,514 train / 1,841 dev / 1,816 test | 4 (`Positive`, `Negative`, `Mixed_feelings`, `unknown_state`) | 10.42 | 43.58% | 6.19% |

Auxiliary corpora used in early pipeline verification and transliteration diagnostics (Notebooks 01–07):
- **Dakshina Hindi–English transliteration lexicon** (Roark et al., 2020; CC BY-SA 4.0) — included in `data/raw/dakshina/`.
- **Multilingual Amazon Reviews Corpus (MARC, English subset)** (Keung et al., 2020) — excluded from this repository to respect original redistribution restrictions. To re-run Notebook 01 from scratch, obtain the English JSONL split from an authorised MARC mirror and place it at `data/raw/marc_en_train.jsonl.gz` (Notebook 01 generates `data/processed/marc_en_binary.csv`). All downstream benchmark, transformer and explainability notebooks (Notebooks 08–15) run without MARC.

## 5. Research Methodology

The experimental workflow follows a staged, reproducible pipeline:

1. **Data Parsing and Cleaning:** Strict CoNLL header parsing for SentiMix (`meta <uid> <label>`), UTF-8 mojibake repair via `ftfy.fix_text`, and split-appropriate normalisation (URL/mention removal and lowercasing for classical TF-IDF models; `@user`/`http` normalisation with preserved emojis and native scripts for multilingual transformers).
2. **Development-Set Tuning and Single Test Evaluation:** All classical hyperparameters and transformer epochs are selected exclusively on the official development split. Selected classical models are refitted on `train + dev` and evaluated once on the held-out test set.
3. **Uncertainty Quantification:** Every test weighted F1 score is reported with a 95% bootstrap confidence interval (1,000 resamples, `random_state=42`). Pairwise model comparisons use paired bootstrap resampling over identical test indices.
4. **Post-Hoc Explainability and Faithfulness Auditing:** Word-level attributions are computed on a fixed 300-tweet stratified SentiMix test sample (`100` negative, `100` neutral, `100` positive, `random_state=42`) with verified 1-to-1 CoNLL token and language-tag (`Hin`, `Eng`, `O`) alignment.

## 6. Classical Machine Learning Models

Classical models use `TfidfVectorizer(ngram_range=(1, 2), max_features=10000)` implemented in `scikit-learn`:

- **Multinomial Naive Bayes** (`alpha` tuned over `0.01, 0.1, 0.5, 1.0`)
- **Logistic Regression** (`C` tuned over `0.1, 1.0, 10.0`)
- **Linear SVM (`LinearSVC`)** (`C` tuned over `0.01, 0.1, 1.0`, `random_state=42`)
- **Random Forest** (`n_estimators=100`, `max_depth=None`)
- **Majority-Class Baseline** (predicting the most frequent training class)

## 7. Multilingual Transformer Models

Three pretrained multilingual encoders were fine-tuned in PyTorch on Google Colab (NVIDIA Tesla T4 GPU) with `transformers<5` (`4.57.6`), `max_length=64`, `batch_size=32`, AdamW (`lr=2e-5`, weight decay `0.01`, 10% linear warmup, gradient clipping `1.0`), `seed=42`, and up to 4 epochs selecting the best checkpoint on development weighted F1:

- **XLM-RoBERTa (`xlm-roberta-base`)** — evaluated on SentiMix Hinglish, DravidianCodeMix Tamil–English and DravidianCodeMix Malayalam–English.
- **mDeBERTa-v3 (`microsoft/mdeberta-v3-base`)** — evaluated on SentiMix Hinglish (pinning `transformers<5` resolved a Transformers 5.x `word_embeddings._weight` loading bug that produced NaN training loss).
- **Multilingual BERT (`bert-base-multilingual-cased`)** — evaluated on SentiMix Hinglish.

## 8. Explainability Methodology

- **XLM-RoBERTa Word-Level SHAP (`colab/13_shap_explanations_colab.ipynb`):** `shap.Explainer` with a whitespace text masker (`shap.maskers.Text(r"\s+")`, `max_evals=500`) explaining the predicted class probability for each tweet in the 300-tweet stratified sample.
- **Analytical Linear SVM Attribution:** Exact closed-form feature contribution (`weight × TF-IDF`) for the predicted class, mapping unigrams directly to tokens and splitting bigram weights 50/50 across constituent adjacent words.
- **Cross-Model Agreement (`14_shap_figures.ipynb`):** Jaccard similarity between the top-20 words per predicted class (restricted to words with non-zero attribution appearing at least 3 times in that predicted class to suppress single-occurrence noise).
- **Language-Level Attribution (RQ3):** Share of total absolute attribution mass assigned to Hindi (`Hin`) versus English (`Eng`) tokens, compared directly against each language's token frequency share using 95% bootstrap confidence intervals.
- **Faithfulness Check:** Counterfactual prediction flip rate of `XLM-RoBERTa` when deleting the top-3 highest-`|SHAP|` words per tweet versus deleting 3 randomly selected words (`seed=42`).

## 9. Key Experimental Results

All values below are taken directly from the verified output CSV files in `results/`.

### Classification Performance Across Three Code-Mixed Benchmarks

| Dataset | Model | Weighted F1 (%) | 95% Bootstrap CI (%) | Macro F1 (%) | Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SentiMix Hinglish** (3-class) | Majority Baseline | 19.67 | 18.21–21.34 | 17.89 | 36.67 |
| SentiMix Hinglish | Multinomial Naive Bayes (`alpha=0.5`) | 64.96 | 63.30–66.82 | 65.51 | 65.40 |
| SentiMix Hinglish | Random Forest (`n=100`) | 65.05 | 63.33–66.69 | 65.30 | 64.80 |
| SentiMix Hinglish | Logistic Regression (`C=1.0`) | 66.83 | 65.27–68.63 | 67.11 | 66.63 |
| SentiMix Hinglish | Linear SVM (`C=0.1`) | 67.23 | 65.42–68.84 | 67.49 | 67.10 |
| SentiMix Hinglish | mBERT (`bert-base-multilingual-cased`) | 68.62 | 66.98–70.24 | 68.90 | 68.57 |
| SentiMix Hinglish | mDeBERTa-v3 (`microsoft/mdeberta-v3-base`) | 71.47 | 69.86–73.00 | 71.82 | 71.43 |
| SentiMix Hinglish | **XLM-RoBERTa (`xlm-roberta-base`)** | **71.62** | **69.92–73.15** | **71.96** | **71.67** |
| **Tamil–English** (4-class) | Majority Baseline | 44.66 | 42.82–46.53 | 18.70 | 59.72 |
| Tamil–English | Random Forest (`n=100`) | 57.47 | 55.67–59.22 | 39.81 | 63.95 |
| Tamil–English | Linear SVM (`C=1.0`) | 59.42 | 57.78–60.99 | 43.28 | 62.09 |
| Tamil–English | Logistic Regression (`C=1.0`) | 59.57 | 57.85–61.22 | 42.51 | 64.23 |
| Tamil–English | Multinomial Naive Bayes (`alpha=0.1`) | 60.64 | 59.02–62.16 | 45.13 | 63.25 |
| Tamil–English | **XLM-RoBERTa (`xlm-roberta-base`)** | **63.52** | **61.97–64.99** | **48.73** | **65.43** |
| **Malayalam–English** (4-class) | Majority Baseline | 24.42 | 22.14–26.66 | 14.68 | 41.57 |
| Malayalam–English | Random Forest (`n=100`) | 64.02 | 61.70–66.44 | 54.01 | 66.13 |
| Malayalam–English | Multinomial Naive Bayes (`alpha=0.1`) | 66.22 | 63.93–68.40 | 58.03 | 67.46 |
| Malayalam–English | Logistic Regression (`C=1.0`) | 66.86 | 64.58–69.16 | 57.37 | 68.72 |
| Malayalam–English | Linear SVM (`C=1.0`) | 68.19 | 65.87–70.46 | 60.61 | 69.00 |
| Malayalam–English | **XLM-RoBERTa (`xlm-roberta-base`)** | **71.46** | **69.23–73.61** | **62.41** | **72.14** |

### Paired Bootstrap Significance Tests on SentiMix (`results/summary/table_c_paired_bootstrap.csv`)

- **XLM-RoBERTa vs Linear SVM:** `+4.41` percentage points (`95% CI [+2.77, +6.15]`, statistically significant, `p < 0.05`).
- **mDeBERTa-v3 vs Linear SVM:** `+4.24` percentage points (`95% CI [+2.59, +5.91]`, statistically significant, `p < 0.05`).
- **mDeBERTa-v3 vs XLM-RoBERTa:** `-0.17` percentage points (`95% CI [-1.54, +1.37]`, not statistically significant).

### Explainability, Language Attribution and Faithfulness (`results/shap/`)

- **Cross-Model Top-20 Word Overlap (min. 3 occurrences, `top20_overlap_min3.csv`):** Jaccard similarity is **0.5385** for positive predictions (14/26 shared), **0.3793** for negative predictions (11/29 shared), and **0.0811** for neutral predictions (3/37 shared).
- **Hindi vs English Attribution Share (`rq3_hin_vs_eng_only.csv`):** A statistically clear Hindi attribution lean appears **only on predicted negative tweets**—Linear SVM assigns `83.69%` (`95% CI [80.45%, 86.66%]`) against `71.00%` Hindi token share, and XLM-RoBERTa assigns `73.70%` (`95% CI [69.27%, 77.93%]`) against `67.53%` Hindi token share. For neutral and positive predictions, both models' 95% confidence intervals span the baseline token share.
- **Faithfulness Check (`faithfulness_with_ci.csv`):** Deleting the top-3 `|SHAP|` words flips XLM-RoBERTa's prediction on **41.33%** (`124/300`, `95% CI [35.90%, 46.98%]`) of tweets, compared with **11.00%** (`33/300`, `95% CI [7.94%, 15.05%]`) when deleting 3 random words—a **+30.33 percentage point** faithfulness margin.

## 10. Repository Structure

```text
crosslingual-sentiment-research/
├── 01_dataset_verification.ipynb
├── 02_sentimix_preparation.ipynb
├── 03_text_preprocessing.ipynb
├── 04_pipeline_analysis.ipynb
├── 05_language_identification.ipynb
├── 06_classical_nlp_baseline.ipynb
├── 07_vocabulary_construction.ipynb
├── 08_official_benchmark.ipynb
├── 09_dravidian_first_look.ipynb
├── 10_gap_analysis.ipynb
├── 12_results_summary.ipynb
├── 14_shap_figures.ipynb
├── colab/
│   ├── 11_transformers_sentimix_colab.ipynb
│   ├── 13_shap_explanations_colab.ipynb
│   ├── 15_transformers_additional_colab.ipynb
│   ├── colab_instructions.txt
│   └── upload_to_colab.py
├── data/
│   ├── raw/
│   │   ├── dakshina/
│   │   ├── dravidian/DravidianCodeMix/
│   │   └── sentimix_official/
│   └── processed/
├── figures/
│   ├── shap/
│   └── summary/
├── results/
│   ├── cv/
│   ├── dravidian/
│   ├── gap_analysis/
│   ├── official/
│   ├── shap/
│   ├── summary/
│   ├── transformers/
│   └── restart_run_all_20261201.txt
├── readme.txt
├── requirements.txt
├── .gitignore
└── README.md
```

## 11. Software and System Requirements

- **Tested Local Environment:** MacBook Pro (Intel Core i5, 8 GB RAM, macOS 12.7.6), Python `3.12.0`, `scikit-learn 1.8.0`, `pandas`, `numpy`, `matplotlib`, `ftfy`, `shap`.
- **Tested Cloud GPU Environment:** Google Colab (free tier, NVIDIA Tesla T4 GPU), `PyTorch 2.11.0+cu130`, `transformers 4.57.6` (pinned `<5`), `sentencepiece`, `protobuf`, `ftfy`, `shap`.
- **Pinned Local Dependencies:** See `requirements.txt`.

## 12. Local VS Code Installation

```bash
git clone <repository-url>
cd crosslingual-sentiment-research
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

1. Open the repository root folder in **Visual Studio Code**.
2. Install the official Microsoft **Python** and **Jupyter** extensions.
3. Press `Cmd+Shift+P` (`Ctrl+Shift+P` on Windows/Linux) → `Python: Select Interpreter` → choose `.venv/bin/python`.
4. Open any local notebook (`01`–`10`, `12`, `14`), select the `.venv` kernel in the top-right corner, and run cells from the repository root so all relative paths (`data/`, `results/`, `figures/`) resolve cleanly.

## 13. Google Colab GPU Configuration

The three GPU notebooks (`colab/11_transformers_sentimix_colab.ipynb`, `colab/13_shap_explanations_colab.ipynb` and `colab/15_transformers_additional_colab.ipynb`) are designed for Google Colab:

1. Upload the `colab/` folder and `data/raw/` splits to Google Drive under `MyDrive/thesis/colab_upload/` (or follow `colab/colab_instructions.txt`).
2. Open the notebook in Google Colab and set **Runtime → Change runtime type → T4 GPU**.
3. Run all cells from top to bottom. Each notebook pins `"transformers<5"` automatically and writes compact CSV prediction and attribution files back to `results/transformers/` and `results/shap/` while storing temporary model checkpoints on Colab's local `/content/models/` disk.

## 14. Notebook Execution Order

| Order | Notebook | Environment | Primary Role |
| :---: | :--- | :--- | :--- |
| 1 | `01_dataset_verification.ipynb` | Local CPU | Initial MARC and SentiMix dataset integrity checks |
| 2 | `02_sentimix_preparation.ipynb` | Local CPU | CoNLL parsing and SentiMix binary/3-class preparation |
| 3 | `03_text_preprocessing.ipynb` | Local CPU | Text cleaning and baseline language-tagging diagnostics |
| 4 | `04_pipeline_analysis.ipynb` | Local CPU | Token distribution and tweet length analysis |
| 5 | `05_language_identification.ipynb` | Local CPU | 10-fold `StratifiedGroupKFold` token-level language identification |
| 6 | `06_classical_nlp_baseline.ipynb` | Local CPU | Exploratory 10-fold classical sentiment baseline |
| 7 | `07_vocabulary_construction.ipynb` | Local CPU | Code-mixed vocabulary coverage and language breakdown |
| 8 | `08_official_benchmark.ipynb` | Local CPU | Official SentiMix TF-IDF tuning and 95% bootstrap CIs |
| 9 | `09_dravidian_first_look.ipynb` | Local CPU | Official DravidianCodeMix 4-class TF-IDF tuning and 95% CIs |
| 10 | `10_gap_analysis.ipynb` | Local CPU | Cross-corpus error, confusion matrix and mojibake analysis |
| 11 | `colab/11_transformers_sentimix_colab.ipynb` | Google Colab GPU | Fine-tuning `XLM-RoBERTa` and `mDeBERTa-v3` on SentiMix |
| 12 | `12_results_summary.ipynb` | Local CPU | Dynamic aggregation of Tables A, B and C (paired bootstrap) |
| 13 | `colab/13_shap_explanations_colab.ipynb` | Google Colab GPU | Word-masked SHAP, Linear SVM attribution, RQ3 and faithfulness |
| 14 | `14_shap_figures.ipynb` | Local CPU | Min-3 top-word tables, Jaccard overlap and 300-DPI SHAP figures |
| 15 | `colab/15_transformers_additional_colab.ipynb` | Google Colab GPU | Fine-tuning `mBERT` (SentiMix) and `XLM-RoBERTa` (Tamil & Malayalam) |

## 15. Reproducing the Research Results

All 12 local CPU notebooks were verified end-to-end via a clean virtual environment `Restart & Run All` audit recorded in `results/restart_run_all_20261201.txt`, confirming **132/132** output files in `results/` matched baseline SHA-256 checksums byte-for-byte. Pre-computed Colab transformer prediction CSVs (`results/transformers/*_test_preds.csv`) and SHAP attribution files (`results/shap/word_attributions.csv`) are included so that Notebooks 12 and 14 reproduce every summary table, statistical test and publication figure locally in under two minutes without requiring a GPU.

## 16. Research Visualisations

Selected 300-DPI figures generated directly by `14_shap_figures.ipynb`:

### Top Sentiment-Driving Words by Model and Predicted Class (Min. 3 Occurrences)
![Top 10 words by mean absolute SHAP attribution](figures/shap/fig5_top_words_min3.png)

### Cross-Model Top-20 Vocabulary Agreement (Jaccard Similarity)
![Jaccard similarity between XLM-RoBERTa and Linear SVM](figures/shap/fig6_jaccard_min3.png)

### Hindi Attribution Mass Share vs. Corpus Token Share (RQ3)
![Hindi attribution share with 95% bootstrap confidence intervals](figures/shap/fig7_rq3_hindi_share.png)

### Faithfulness Verification via Word Deletion
![Top-3 SHAP deletion vs random-3 word deletion flip rates](figures/shap/fig8_faithfulness.png)

## 17. Limitations

- Token-level SHAP explanations and faithfulness checks were conducted on the SentiMix Hinglish test set (300 stratified tweets) where word-level CoNLL language tags are natively annotated; DravidianCodeMix Tamil–English and Malayalam–English comments lack gold token-level language tags and are left for future explainability work.
- Transformer fine-tuning used a single fixed random seed (`seed=42`) and a `max_length=64` sequence budget to fit within Google Colab free-tier GPU constraints.
- Word-deletion faithfulness measures local sensitivity under token removal and does not capture deeper syntactic or pragmatic interactions across multi-word expressions.

## 18. Academic References

- Bontempo, P. (2026) *EnTaCs: Analyzing the Relationship Between Sentiment and Language Choice in English-Tamil Code-Switching*. arXiv:2603.26587.
- Chakravarthi, B. R., Muralidaran, V., Priyadharshini, R. and McCrae, J. P. (2020/2022) 'DravidianCodeMix: Sentiment analysis and offensive language identification dataset for Dravidian languages in code-mixed text', *Language Resources and Evaluation*, 56, pp. 765–806.
- Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019) 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding', *Proceedings of NAACL-HLT*, pp. 4171–4186.
- Gautam, A., Mathur, P., Gosangi, R., Mahata, D., Sawhney, R. and Shah, R. R. (2021) 'Translate and Classify: Improving Sequence Level Classification for English-Hindi Code-Mixed Data', *Proceedings of CALCS at NAACL*, pp. 15–25.
- He, P., Gao, J. and Chen, W. (2023) 'DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing', *ICLR 2023*.
- Keung, P., Lu, Y., Szarvas, G. and Smith, N. A. (2020) 'The Multilingual Amazon Reviews Corpus', *Proceedings of EMNLP*, pp. 4563–4568.
- Lundberg, S. M. and Lee, S.-I. (2017) 'A Unified Approach to Interpreting Model Predictions', *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
- Mazumder, S. et al. (2026) *Neither Here Nor There: Cross-Lingual Representation Dynamics of Code-Mixed Text — A Hindi-English Case Study*. arXiv:2603.19771.
- Patwa, P. et al. (2020) 'SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets', *Proceedings of SemEval-2020*, pp. 774–790.
- Priyanshu, A., Vardhan, A., Sivakumar, S., Chhabra, M. and Shrivastava, M. (2021) '"Something Something Hota Hai!" An Explainable Approach towards Sentiment Analysis on Indian Code-Mixed Data', *Proceedings of W-NUT at EMNLP*, pp. 437–444.
- Roark, B. et al. (2020) 'Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset', *Proceedings of LREC*, pp. 2413–2423.
- Tatariya, K. et al. (2024) 'Sociolinguistically Informed Interpretability: A Case Study on Hinglish Emotion Classification', *Proceedings of SIGTYP at EACL*, pp. 86–98.
- Zhang, R. et al. (2023) 'Multilingual Large Language Models Are Not (Yet) Code-Switchers', *Proceedings of EMNLP*, pp. 12567–12582.

## 19. Author and Academic Affiliation

- **Author:** Samith Ravi (Student ID: `x25167995`)
- **Programme:** MSc in Data Analytics — Research Practicum
- **Institution:** School of Computing, National College of Ireland
- **Supervisor:** Dr Christian Horn
