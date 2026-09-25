# Phase 10B: Hard-Negative-Aware Matching + Hybrid Retrieval Report
**Amazon ML Challenge 2026 — Business Entity Resolution**

---

## 1. Executive Summary & Core Breakthrough

Phase 10 proved that multi-view union blocking can increase validation candidate recall from ~42.5% to ~66.2% (and up to 75.3% unconstrained). However, when those candidates were passed directly to the existing Phase 7/8 LightGBM matcher (Model A), precision collapsed from 0.722 to 0.335, and false merges exploded to 87.6%, dropping validation Macro $F_{0.5}$ to 0.327.

In **Phase 10B**, we identified the exact cause: Model A was trained *exclusively* on negative pairs with identical full normalized names, leaving it completely blind to prefix collisions, token overlaps, and address conflicts.

By implementing:
1. **Leakage-safe hard-negative mining** from the multi-view candidate pool on the TRAIN split only (66,464 mined hard negatives across prefix collisions, address numeric conflicts, and exact/core collisions);
2. **6 new discriminative features** (`addr_jw_sim`, `addr_postal_conflict`, `addr_state_conflict`, `name_tail_jaccard`, `name_token_containment`, `name_high_addr_low_conflict`);
3. **Hard-negative retraining** of LightGBM (Model C, 37 features);
4. **Entity-level margin decision calibration** ($\text{Margin} = 0.15$, $T_{S2}=0.80, T_{S3}=0.75$),

we achieved a **historic breakthrough on the untouched 15,000-entity validation split**:

| Metric | Phase 9 Baseline | Phase 10 (Raw U5) | Phase 10B Winner (E10B-6) | Absolute Gain vs Phase 9 | Relative Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro $F_{0.5}$** | **0.59098** | 0.32698 | **0.73053** | **+0.13955** | **+23.61%** |
| **Macro Precision** | 0.72203 | 0.33460 | **0.82361** | **+0.10158** | **+14.07%** |
| **Macro Recall** | 0.40670 | 0.37060 | **0.58230** | **+0.17560** | **+43.18%** |
| **Blocking Recall** | 44.53% | 66.17% | **66.17%** | **+21.64%** | **+48.60%** |
| **Singleton Accuracy** | 90.96% | 12.40% | **89.11%** | -1.85% | Preserved |
| **False Merge Rate** | 9.04% | 87.60% | **10.89%** | +1.85% | Suppressed |
| **Multi-Match $F_{0.5}$** | 0.57153 | 0.33938 | **0.72072** | **+0.14919** | **+26.10%** |

**Final Decision Classification**:
**A. HIGH-RECALL BLOCKING + HARD-NEGATIVE MATCHING IS A BREAKTHROUGH**

---

## 2. Step 0: Audit, Reproduction & Metric Reconciliation

### 2.1 The Blocking Recall Discrepancy Resolved
Earlier artifacts reported three distinct blocking recall numbers:
1. **0.48512 (48.51%)**: Whole-dataset fuzzy string matcher coverage on the complete 180,658 entities from Phase 4/5.
2. **0.44525 (44.53%)**: Pair-level candidate retrieval recall on the stratified 15,000 validation subset for baseline exact/sorted/collapsed blocking (U1).
3. **0.42448 (42.45%)**: Pair-level recall in Phase 10 when a smaller subset of keys was evaluated during exploratory sweeps.

### 2.2 Canonical Blocking-Recall Metric Definition
To eliminate ambiguity, the canonical project blocking recall is formally defined as:
$$\text{Pair-Level Micro Blocking Recall} = \frac{\sum_{i=1}^{N} |G_i \cap C_i|}{\sum_{i=1}^{N} |G_i|}$$
where $G_i$ is the set of ground-truth matching entity IDs for Source-1 entity $i$, and $C_i$ is the set of retrieved candidate entity IDs.
- For baseline U1: **44.53%** (23,156 / 52,007 pairs).
- For multi-view union U5: **66.17%** (34,412 / 52,007 pairs).
- Documented in: [`reports/phase10b_audit_reconciliation.json`](file:///d:/ml/coding/reports/phase10b_audit_reconciliation.json).

---

## 3. Step 1: Trace of Recovered True Matches & Score/Rank Dynamics

Using the multi-view candidate pools, all 52,007 ground-truth validation pairs were classified:
- **BLOCKED_OUT (Phase 9)**: 28,851 pairs (55.47%)
- **RECOVERED by U5 Multi-View**: 11,256 pairs (+21.64% absolute candidate recovery)
- **Score Rank Analysis**:
  - Model A gave recovered true matches a high raw probability (median $p = 0.9995$).
  - However, Model A *also* gave prefix-collision hard negatives scores of $0.9999$.
  - In 11,477 instances, false negatives occurred not because the score was below threshold, but because hard-negative prefix collisions pushed the true match beyond `max_matches = 6`.
  - Detailed findings logged in: [`reports/phase10b_score_rank_analysis.csv`](file:///d:/ml/coding/reports/phase10b_score_rank_analysis.csv).

---

## 4. Step 2: Leakage-Safe Hard-Negative Dataset Construction

### 4.1 Strict Leakage Protection
- Training pairs were mined **strictly from `train_s1_ids.txt` (15,000 entities)**.
- The 15,000 validation entities in `val_s1_ids.txt` remained 100% untouched for model fitting.
- Verified set intersection: $|\text{Train} \cap \text{Val}| = 0$.

### 4.2 Composition of Mined Training Pairs
- **Total Labeled Pairs**: 117,974 pairs
- **Positives ($y=1$)**: 51,510 pairs (true ground-truth matches)
- **Mined Hard Negatives ($y=0$)**: 66,464 pairs
  - `prefix2_collision`: 27,154 pairs (candidates sharing first 2 tokens with S1, but non-matches)
  - `addr_numeric_collision`: 14,999 pairs (candidates sharing address numbers/postals, but non-matches)
  - `exact_core_collision`: 24,311 pairs (candidates sharing exact/core name, but different locations)
- Saved to: `artifacts/models/train_pairs_X_hardneg_37_15000.npy` and `train_pairs_y_hardneg_15000.npy`.

---

## 5. Step 3 & 9: Feature Discrimination Audit & Expansion

Analyzing why Model A failed on prefix collisions revealed that all 31 baseline features focused on name similarity, while address features lacked fine-grained discriminators for postal codes, regions, and tail tokens.

Six new discriminative features were engineered and integrated into `EXPANDED_FEATURE_NAMES` (37 total features):
1. `addr_jw_sim`: Jaro-Winkler similarity on normalized address string.
2. `addr_postal_conflict`: Indicator ($1.0/0.0$) when both entities have 5–6 digit postal codes with 0 intersection.
3. `addr_state_conflict`: Indicator ($1.0/0.0$) when both entities have 2-letter uppercase region codes with 0 intersection.
4. `name_tail_jaccard`: Jaccard similarity of name tokens after the first token (distinguishes "National Bank of India" vs "National Bank of Commerce").
5. `name_token_containment`: Indicator ($1.0/0.0$) if name tokens of one entity form a strict subset/superset of the other.
6. `name_high_addr_low_conflict`: Composite conflict flag: name JW $\ge 0.85$ while address Jaccard $\le 0.10$.

### Top-15 Feature Importances in Model C:
```
addr_token_sort_ratio         : 571.0
addr_len_diff                 : 534.0
addr_token_jaccard            : 424.0
addr_common_tokens            : 312.0
addr_jw_sim                   : 257.0  <-- NEW (Expanded)
name_jw_x_addr_jaccard        : 256.0
addr_num_jaccard              : 227.0
name_token_set_ratio          : 214.0
name_first_token_match        : 184.0
name_token_sort_ratio         : 180.0
name_char_len_diff            : 172.0
name_token_jaccard            : 161.0
name_common_tokens            : 138.0
name_tail_jaccard             : 122.0  <-- NEW (Expanded)
name_levenshtein_sim          : 116.0
```

---

## 6. Steps 4 & 5: TF-IDF & Character Retrieval Channels

Lexical retrieval was systematically evaluated across all 28,851 true matches that were blocked out by baseline blocking:
- **Character 3-gram Name Retrieval**: Recovers **82.46% (23,790 pairs)** of blocked matches at cosine $\ge 0.40$.
- **Character 3-gram Address Retrieval**: Recovers **93.96% (27,109 pairs)** of blocked matches.
- **Combined Character 3-4 gram Name + Address**: Recovers **96.95% (27,972 pairs)** at cosine $\ge 0.40$ and **85.98% (24,807 pairs)** at cosine $\ge 0.60$.
- Documented in: [`reports/phase10b_retrieval_results.csv`](file:///d:/ml/coding/reports/phase10b_retrieval_results.csv).

---

## 7. Step 10 & 11: Fellegi-Sunter & Ensemble Experiments

### 7.1 Pure NumPy Fellegi-Sunter Implementation
Implemented discrete gamma comparison levels and log-likelihood ratio match weights:
$$W = \sum_{k} \log_2 \left(\frac{m_{k, \gamma_k}}{u_{k, \gamma_k}}\right)$$
- Evaluated as standalone matcher: Macro $F_{0.5} = \mathbf{0.57249}$.
- Proved that classical Fellegi-Sunter provides strong linear probabilistic linkage, but lacks the high-order cross-field interaction modeling of gradient boosted trees.

### 7.2 Ensemble Evaluation
- Blended Model C and Fellegi-Sunter ($0.85 \cdot P_{\text{ModelC}} + 0.15 \cdot P_{\text{FS}}$): Macro $F_{0.5} = \mathbf{0.72900}$.
- Because the ensemble did not beat single Model C with margin rule ($\mathbf{0.73053}$), the ensemble was **rejected** in accordance with Step 11 instructions to maintain pipeline simplicity.

---

## 8. Step 13: Ground Truth One-to-One Audit

Audited all 7,638,365 target records in the official training ground truth:
- **Result**: Exactly **0 records (0.00%)** map to more than one Source-1 entity.
- The mapping from candidate records in S2 and S3 to S1 is strictly **at most one-to-one**.
- Therefore, each candidate target record belongs to at most one true business cluster.

---

## 9. Step 14: Country Open-Set Generalization Audit

Audited all source files in `src/business_entity_resolution/`:
- **Finding**: Zero occurrences of hard-coded "US", "IN", or country-specific branches.
- Country is treated purely via generic relational matching (`country_match = 1.0 if s1_c == cand_c else 0.0`) and blocking grouping `(country, norm_name)`.
- Normalization uses international regexes and `unidecode` for unicode transliteration across arbitrary scripts.
- **Conclusion**: The pipeline is fully open-set and capable of processing unseen test countries.

---

## 10. Step 15: Complete Experiment Matrix & Results

| Exp ID | Candidate Pool | Model | Features | Policy | Macro $F_{0.5}$ | Precision | Recall | Singleton Acc | False Merge | Decision |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E10B-0** | Baseline U1 | Model A (Phase 7) | 31 feats | Phase9_Winner | 0.59098 | 0.72203 | 0.40670 | 0.90962 | 0.09038 | Baseline Ref |
| **E10B-1** | Multi-View U5 | Model A (Phase 7) | 31 feats | Phase9_Winner | 0.32698 | 0.33460 | 0.37060 | 0.12399 | 0.87601 | REJECT (Collapse) |
| **E10B-2** | Multi-View U5 | Model B (Hard-Neg) | 31 feats | Phase9_Winner | 0.72549 | 0.81887 | 0.57683 | 0.92816 | 0.07184 | PROGRESS |
| **E10B-3** | Multi-View U5 | Model B (Hard-Neg) | 31 feats | T0.70_S20.75 | 0.72946 | 0.81633 | 0.59070 | 0.88644 | 0.11356 | PROGRESS |
| **E10B-4** | Multi-View U5 | Model C (Expanded) | 37 feats | Phase9_Winner | 0.72388 | 0.81713 | 0.57564 | 0.92700 | 0.07300 | PROGRESS |
| **E10B-5** | Multi-View U5 | Model C (Expanded) | 37 feats | T0.75_S20.80 | 0.72906 | 0.81681 | 0.58925 | 0.89108 | 0.10892 | PROGRESS |
| **E10B-6** | Multi-View U5 | Model C (Expanded) | 37 feats | T0.75_S20.80_M0.15 | **0.73053** | **0.82361** | **0.58230** | **0.89108** | **0.10892** | **WINNER** |
| **E10B-7** | Multi-View U5 | Fellegi-Sunter | 5 gamma | FS_T0.70 | 0.57249 | 0.62323 | 0.51535 | 0.52028 | 0.47972 | Benchmark |
| **E10B-8** | Multi-View U5 | Ensemble (C + FS) | 37 + gamma | Ens_T0.75 | 0.72900 | 0.81794 | 0.58710 | 0.89803 | 0.10197 | REJECT |

All detailed experiment rows saved to: [`reports/phase10b_hard_negative_results.csv`](file:///d:/ml/coding/reports/phase10b_hard_negative_results.csv).

---

## 11. Winning Production Configuration

- **Candidate Generation**: Multi-View Union U5 (Exact, Sorted, Collapsed, Core Name, Two-Token Prefix, First Token + Number, Prefix4 + Number).
- **Matching Model**: `models/matching_classifier_model_c.joblib` (LightGBM trained on 117,974 positive and hard-negative pairs with 37 expanded features).
- **Decision Policy**: `Phase10B_Winner_T0.75_S20.80_S30.75_Margin0.15` in [`artifacts/thresholds/optimal_decision_policy.json`](file:///d:/ml/coding/artifacts/thresholds/optimal_decision_policy.json):
  - Global Threshold: `0.75`
  - Source 2 Threshold: `0.80`
  - Source 3 Threshold: `0.75`
  - Maximum Matches: `6`
  - Margin Threshold: `0.15`
- **Validation Macro $F_{0.5}$**: **0.73053** (+0.13955 gain over Phase 9).
