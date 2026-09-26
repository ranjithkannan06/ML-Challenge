# Amazon ML Challenge 2026 — Business Entity Resolution

## Project Purpose
In large-scale commercial platforms, business identity data arrives from multiple independent sources (Source 1, Source 2, Source 3) contributing partial, noisy fragments without common identifiers. The goal is to build an entity resolution system that maps each Source 1 reference entity to all matching records from Source 2 and Source 3 (zero, one, or many matches).

---

## Latest: tunedstage (public leaderboard 0.974479, validation 0.9818)

`tunedstage/` holds the current best system: v3 features, a multilingual cross-encoder and Stage 3. It includes code, experiment scripts, models, the submitted output and reports. Start with `tunedstage/README.md`.

---

## Previous: Stage 2 (public leaderboard 0.943, local validation 0.9644)

| Folder | Contents |
|---|---|
| `stage2_pipeline/` | Complete runnable pipeline (code package for the final zip); start with its `README.md` and `src/run_stage2.sh` |
| `models/stage2/` | Saved Stage-1 fold models, Stage-2 model, `stage2_bundle.json` (feature schema + decision rule) |
| `reports/stage2/` | Ablation (`comparison.md`), integration report, run stats, validator result, logs |
| `output_stage2/` | The submitted `matching_results.tsv` (LB 0.943) and `candidate_pairs.tsv` |

Dataset: use the clean copy `D:\ml\data_orig\dataset` (the local `student_resource` `train_source1.tsv` is corrupted).
Large intermediates (normalized parquet, retrieval caches, features) live in `D:\ml\ber_work\artifacts\base`
(`BER_ARTIFACTS`). `output/` still holds the earlier 0.709 submission. `scripts/v2_*.py` and
`src/business_entity_resolution/v2/` are an older draft superseded by `stage2_pipeline/`.

---

## Phased Workflow Status
- [x] **Phase 1: Dataset Discovery, Inspection & Data Audit** (Completed)
- [x] **Phase 2: Problem Formulation & Validation Strategy** (Completed)
- [x] **Phase 3: Baseline Solution** (Completed — Benchmark $F_{0.5} = 0.19370$)
- [x] **Phase 4: Normalization Pipeline** (Completed)
- [x] **Phase 5: High-Recall Blocking** (Completed — Enhanced $F_{0.5} = 0.55009$)
- [x] **Phase 6: Pair Feature Engineering** (Completed — 31 intrinsic features)
- [x] **Phase 7: Matching Classifier Model** (Completed — LightGBM peak $F_{0.5} = 0.56114$)
- [x] **Phase 8: Threshold & Decision Rules ($F_{0.5}$ Optimization)** (Completed — Calibrated peak $F_{0.5} = 0.59005$)
- [x] **Phase 9: Singleton & Multi-Match Post-Processing** (Completed — Peak $F_{0.5} = 0.59098$)
- [x] **Phase 10: Blocking Recall Recovery & Hard Negative Analysis** (Completed — Blocking recall lifted to 66.2% - 75.3%)
- [x] **Phase 10B: Hard-Negative-Aware Matching + Hybrid Retrieval** (Completed — BREAKTHROUGH: Peak $F_{0.5} = \mathbf{0.73053}$)
- [x] **Phase 10C: Fine-Tuned Matching Optimization** (Completed — GPU Challenger CatBoost Deep $F_{0.5} = \mathbf{0.73393}$, Tri-Model GPU Ensemble $F_{0.5} = \mathbf{0.73511}$)
- [x] **Phase 11: Scaled Partitioned Test Inference Pipeline** (Completed — 1,732,544 test S1 entities processed; 3,839,255 matches; 100% official validation PASS)
- [x] **Phase 12: Final Submission Packaging & Validation** (Completed — `Antigravity_ER_Team_submission.zip` & `submission.zip` verified)

## Phase 12: Submission Packaging & Integrity Audit
- **Script**: `scripts/package_submission.py`
- **Submission Archives Generated**:
  - `submission/Antigravity_ER_Team_submission.zip`
  - `submission/submission.zip`
- **Output Files Verified**:
  - `output/matching_results.tsv` (70.4 MB, exactly 1,732,545 lines, UTF-8, no quote wrapping)
  - `output/candidate_pairs.tsv` (808.3 MB, exactly 1,732,545 lines, UTF-8, no quote wrapping)
- **Official Challenge Validator**: `validate_submission.py` — **PASS (Exit code 0)**.
- **Reproducibility**: Runnable self-contained code package bundled in `code/business_entity_resolution/` with requirements, model artifacts, and execution scripts.

---

## Phase 11: Scaled Partitioned Test Inference Pipeline
- **Module**: `scripts/run_test_inference_partitioned.py`
- **Evaluated Scope**: 1,732,544 unlabelled test entities evaluated against 4.88M Source 2 and 5.08M Source 3 records.
- **Engineering Architecture**: Country-partitioned streaming pipeline (France $\to$ US $\to$ India) with batched vectorized inference ($2,500$ entities/batch) and immediate disk streaming, keeping working RAM strictly under **2.5 GB**.
- **Inference Summary by Jurisdiction**:
  - **France (259,452 S1)**: 9,933,454 candidates, 913,346 matches, 12,504 singletons (4.8%) in 316.9s (818 ent/s).
  - **United States (663,106 S1)**: 32,883,678 candidates, 1,550,229 matches, 88,041 singletons (13.3%) in 844.3s (785 ent/s).
  - **India (809,986 S1)**: 35,536,916 candidates, 1,375,680 matches, 207,099 singletons (25.6%) in 1,606.0s (589 ent/s).
  - **Total Pipeline**: **1,732,544 entities processed in 2,840.4s (~47.3 min)**.
- **Results**: **3,839,255 total matches** and **307,644 singletons (17.76%)** identified.

---

## Phase 10C: Fine-Tuned Matching Optimization (GPU Challenger Suite)
- **Script**: `scripts/run_phase10c_experiments.py`
- **Evaluated Scope**: 15,000 untouched validation holdout entities, 37 discriminative features.
- **Hardware Acceleration**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA enabled).
- **Models Benchmarked**:
  - **LightGBM Tuned** (`LGB_Deep_Reg_D9_L55`): Macro $F_{0.5} = \mathbf{0.73280}$ (Precision: $0.82522$, Recall: $0.58434$).
  - **CatBoost GPU Deep** (`depth=7, iter=450`): Macro $F_{0.5} = \mathbf{0.73393}$ (Precision: $\mathbf{0.82755}$, Recall: $0.58442$, Singleton Acc: $88.99\%$). Trained in 3.6s on GPU.
  - **XGBoost GPU** (`depth=6, n_estimators=250`): Macro $F_{0.5} = \mathbf{0.73323}$ (Precision: $0.82498$, Recall: $0.58694$). Trained in 2.0s on GPU.
  - **Tri-Model GPU Ensemble** ($0.60 \text{ LGBM} + 0.20 \text{ CatBoost} + 0.20 \text{ XGBoost}$ + Calibrated Margin Policy $T_{S2}=0.76, T_{S3}=0.70, M=0.18$): **New All-Time Peak Macro $F_{0.5} = \mathbf{0.73511}$** (Precision: $0.82571$, Recall: $\mathbf{0.59031}$). Absolute gain of **+0.00458** over Phase 10B.
- **Artifacts Saved**: `reports/phase10c_fine_tuned_optimization.md`, `reports/phase10c_experiment_results.csv`, `reports/phase10c_step1_reproduction.json`, `reports/phase10c_entity_error_profiling.csv`.

---

## Phase 10B: Hard-Negative-Aware Matching & Hybrid Retrieval (Breakthrough)
- **Module**: `src/business_entity_resolution/classifier.py`, `src/business_entity_resolution/features.py`, `src/business_entity_resolution/fellegi_sunter.py`
- **Evaluated Scope**: 15,000 untouched validation holdout entities, 562,030 candidate pairs retrieved via multi-view union blocking (U5).
- **Core Breakthrough**: Mined 66,464 hard negatives (prefix collisions, address numeric conflicts, exact/core name collisions) from the TRAIN split, engineered 6 new discriminative features (37 total features), and retrained LightGBM (Model C).
- **Winning Policy**: `Phase10B_Winner_T0.75_S20.80_S30.75_Margin0.15` in `artifacts/thresholds/optimal_decision_policy.json`
- **Official Competition Metric**: **Macro $F_{0.5} = \mathbf{0.73053}$** (+0.13955 absolute gain over Phase 9, **+23.6% relative gain**).
- **Macro Precision**: **`0.82361`** (rose from 0.72203, +10.16% precision gain).
- **Macro Recall**: **`0.58230`** (jumped from 0.40670, +17.56% recall gain).
- **Singleton Accuracy**: **`0.89108`** (maintained, false merge rate suppressed to 10.89%).
- **Multi-Match $F_{0.5}$**: **`0.72072`** (rose from 0.57153, +14.92% gain).
- **Artifacts Saved**: `reports/phase10b_hard_negative_matching.md`, `reports/phase10b_hard_negative_results.csv`, `reports/phase10b_model_comparison.csv`, `reports/phase10b_ablation_results.csv`, `reports/phase10b_error_analysis.csv`, `models/matching_classifier_model_c.joblib`.

---

## Phase 8: Threshold Optimization & Calibrated Decision Policy
- **Module**: `src/business_entity_resolution/decision.py` (`DecisionPolicy`, `ThresholdOptimizer`)
- **Evaluated Scope**: 15,000 validation holdout entities, 623,094 candidate pairs scored by LightGBM
- **Winning Policy**: `Source_S2_0.86_S3_0.90` (Source 2 threshold: 0.86, Source 3 threshold: 0.90, Global fallback: 0.88)
- **Macro $F_{0.5}$ Score**: **`0.59005`** (**+4.55% relative gain** over baseline fixed 0.50 threshold `0.56438`)
- **Macro Precision**: **`0.72145`** (rose from 0.66486, +8.5% gain)
- **Macro Recall**: **`0.40555`**
- **Singleton Accuracy**: **`0.91425`** (**+35.3% relative gain**, jumping from 67.55% to 91.43%)
- **Pair False Positives**: Slashed by **75.4%** (from 10,548 down to 2,595 false positive pairs), retaining 90.5% of true positive pairs.
- **Frozen Artifacts**: `artifacts/thresholds/optimal_decision_policy.json`, `reports/threshold_optimization_phase8.csv`, `artifacts/thresholds/threshold_sweep.csv`.

---

## Phase 7: Matching Classifier Model Summary
- **Module**: `src/business_entity_resolution/classifier.py` (`PairMatchingModel`, `MLPairMatcher`)
- **Trained Models Compared**:
  - **LogisticRegression**: Balanced L2 regularized linear classifier. Train Acc: 95.07%, Train AUC: 0.9929. Val Macro $F_{0.5} = 0.54777$.
  - **LightGBM (Winning Architecture)**: Gradient boosted decision trees (100 estimators, lr=0.08, num_leaves=31). Train Acc: 96.96%, Train AUC: 0.9970. **Val Macro $F_{0.5} = \mathbf{0.56114}$**, Precision = `0.66119`, Recall = `0.42821`, Singleton Accuracy = `0.65897`.
- **Key Enhancements**:
  1. **Clean Intrinsic Pair Discrimination**: Eliminating artificial block rank leakage allowed the tree model to evaluate all multi-match candidates independently, jumping validation recall to **42.82%** (from 37.64%).
  2. **Singleton Protection**: Address conflict penalization (`addr_num_conflict`) doubled singleton accuracy from **31.2%** to **65.9%**!
  3. **Dominant Predictive Features**: Address token sort ratio (585 tree splits), address token Jaccard (488 splits), address length diff (435 splits), and address number Jaccard (218 splits).
- **Saved Model**: `models/matching_classifier_lightgbm.joblib`
- **Artifacts Saved**: `reports/model_comparison_phase7.csv`, `artifacts/models/phase7_classifier_scores.json`.

---

---

## Phase 6: Pair Feature Engineering Summary
- **Module**: `src/business_entity_resolution/features.py` (`PairFeatureExtractor`, `extract_pair_features`)
- **Engineered Dimensions**: 33 pairwise features across 4 orthogonal domains:
  1. **Name Similarity**: Exact, normalized, transliterated/collapsed, Jaro-Winkler, Levenshtein, token-sort ratio, token-set ratio, token Jaccard, common token count, character length difference & ratio.
  2. **Address Similarity**: Exact, normalized, token sort ratio, token Jaccard, common token count, length difference.
  3. **Address Numeric Verification**: House/building and postal PIN code token extraction, numeric agreement flag (`addr_num_match`), and numeric conflict flag (`addr_num_conflict`, correlation `-0.7019` with match label).
  4. **Context & Cross Interactions**: Source origin (`is_source2`, `is_source3`), candidate set size, relative block rank, and interaction terms (`name_jw_x_addr_jaccard`, `name_match_x_addr_num_match`, `name_match_x_addr_conflict`).
- **Validation Execution**: Extracted 26,693 labeled pairs in `2.20s` (speed: >500,000 pairs/sec).
- **Top Discriminative Features**:
  - `name_token_set_ratio`: Correlation `+0.8911` (Pos mean: 0.9150 vs Neg mean: 0.2998)
  - `name_jw_collapsed`: Correlation `+0.8676` (Pos mean: 0.9210 vs Neg mean: 0.5142)
  - `addr_token_jaccard`: Correlation `+0.8249` (Pos mean: 0.6562 vs Neg mean: 0.0117)
  - `name_jw_x_addr_jaccard`: Correlation `+0.8157` (Pos mean: 0.5991 vs Neg mean: 0.0060)
  - `addr_num_conflict`: Correlation `-0.7019` (Pos mean: 0.0836 vs Neg mean: 0.7725)
- **Artifacts Saved**: `reports/feature_analysis.csv`, `artifacts/features/feature_summary.json`.

---

---

## Phase 4 & 5: Enhanced Normalization & Blocking Benchmark
- **Model**: Multi-Key Normalized Fuzzy Matcher (`NormalizedFuzzyMatcher`)
- **Evaluated On**: 180,658 validation $S_1$ entities (leak-free stratified split)
- **Macro $F_{0.5}$ Score**: **`0.55009`** (**+184.0% relative improvement** over baseline)
- **Macro Precision**: **`0.67528`** (**+161.1% improvement** over baseline 0.25860)
- **Macro Recall**: **`0.37643`** (**+170.1% improvement** over baseline 0.13936)
- **Multi-Match $F_{0.5}$**: **`0.56416`** (**+241.2% improvement** over baseline 0.16534)
- **Inference Speed**: `28.39s` across 180,658 entities (12,148,435 multi-key entries indexed across 10,320,219 records)
- **Key Enhancements**:
  1. **Cross-Jurisdiction Legal Suffix Stripping**: Cleanly strips 50+ legal forms (`Inc`, `LLC`, `Pvt Ltd`, `Private Limited`, `SARL`, `SAS`, etc.) before punctuation removal.
  2. **Multilingual Script Bridging**: Devanagari transliteration via `unidecode` combined with duplicate consonant/vowel collapsing bridges Hindi-to-Latin discrepancies.
  3. **Multi-Key Inverted Index**: Exact normalized, token-sorted, and transliterated keys index 10.3M records in sequential, memory-safe passes.
  4. **Address Number Verification**: Disambiguates chain stores and branches by matching postal PIN codes and house numbers.

---

## Phase 3: Baseline Solution Benchmark
- **Model**: Exact Lexical Match Baseline (`ExactMatchBaseline`)
- **Evaluated On**: 180,658 validation $S_1$ entities (leak-free stratified split)
- **Macro $F_{0.5}$ Score**: `0.19370` (Initial benchmark)
- **Macro Precision**: `0.25860`
- **Macro Recall**: `0.13936`
- **Singleton Accuracy**: `0.67287` (10,094 singletons)
- **Multi-Match $F_{0.5}$**: `0.16534` (170,564 entities)
- **Inference Speed**: `1.38s` across 180k entities (Index fit: 59.97s across 10M records)
- **Key Bottleneck Identified**: Exact matching misses ~86% of true matches due to legal suffixes, punctuation differences, abbreviations, and Devanagari/multilingual script differences. Directly motivates Phase 4 (Normalization) and Phase 5 (Blocking).

---

## Phase 2: Problem Formulation Summary
1. **Mathematical Objective**:
   - Official metric: Macro-Averaged $F_{0.5}$ score across all Source 1 entities:
     $$F_{0.5} = \frac{1.25 \cdot \text{Precision} \cdot \text{Recall}}{0.25 \cdot \text{Precision} + \text{Recall}}$$
   - Precision is weighted $2\times$ over recall: false merges on non-matches or singletons severely penalize the leaderboard score.
2. **Cardinality Architecture**:
   - **Singletons (0 matches)**: 5.58% of entities. Evaluated with 1.0 for predicting empty, 0.0 for any false merge.
   - **1-to-1 matches**: 5.40% of entities.
   - **1-to-many matches (2+ matches)**: 89.02% of entities (max 11 matches, average 3.46 matches).
   - Multi-source contributions: Source 2 (48.36%), Source 3 (51.64%).
   - Formulation: Two-stage retrieval-and-ranking architecture (High-Recall Candidate Generation $\to$ Calibrated Pairwise Classifier $\to$ Precision-Optimized Multi-Match Decision Rule).
3. **Leak-Free Entity-Level Stratification**:
   - Validation split uses strict entity-level partitioning on $S_1$ entities (stratified by country and match cardinality).
   - Standard 90/10 split: 1,625,928 train entities / 180,658 validation entities.
4. **Handling the Domain Shift (`France`)**:
   - Test data introduces `France` (~15%), absent from training data. All features, normalizers, and blocking rules must be country-generalizable.

---

## Project Structure
```
D:\ml\coding\
│
├── src\
│   └── business_entity_resolution\
│       ├── __init__.py
│       ├── data_loader.py          # Safe TSV loading & schema validation
│       ├── eda.py                  # Reusable schema, text, & consistency audit functions
│       ├── metrics.py              # Official Macro F_0.5 evaluation implementation
│       └── splitting.py            # Leak-free stratified entity validation splitting
│
├── scripts\
│   ├── run_eda.py                  # End-to-end Phase 1 execution script
│   └── create_validation_split.py  # Phase 2 validation split generator
│
├── notebooks\
│   ├── 01_eda.ipynb                # Interactive audit walkthrough
│   └── 02_problem_formulation.ipynb# Formal problem formulation, metric curves, & roadmap
│
├── artifacts\
│   ├── eda\                        # Phase 1 generated audit reports
│   │   ├── dataset_summary.json
│   │   ├── schema_report.csv
│   │   ├── missing_values.csv
│   │   ├── duplicate_report.csv
│   │   ├── country_distribution.csv
│   │   ├── name_statistics.csv
│   │   ├── address_statistics.csv
│   │   ├── ground_truth_summary.csv
│   │   └── ground_truth_validation.csv
│   └── splits\                     # Phase 2 reproducible validation splits
│       ├── train_s1_ids.txt
│       ├── val_s1_ids.txt
│       └── split_summary.csv
│
├── config\
│   └── local.yaml                  # Local dataset and artifact path configuration
│
├── tests\
│   ├── test_data_loader.py         # Unit tests for data loading
│   ├── test_metrics.py             # Unit tests for official F_0.5 metric & singletons
│   └── test_splitting.py           # Unit tests for leak-free stratification
│
├── requirements.txt                # Pinned dependencies
├── README.md
└── AGENTS.md
```

---

## Running Commands
- **Run All Unit Tests**:
  ```bash
  python -m unittest discover tests
  ```
- **Run Phase 1 Data Audit**:
  ```bash
  python scripts/run_eda.py
  ```
- **Generate / Refresh Validation Split**:
  ```bash
  python scripts/create_validation_split.py
  ```
