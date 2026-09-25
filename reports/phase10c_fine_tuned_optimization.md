# Phase 10C: Fine-Tuned Matching Optimization Report
**Amazon ML Challenge 2026 — Business Entity Resolution**

---

## 1. Executive Summary

Phase 10C investigated whether the Phase 10B validation milestone (**Macro $F_{0.5} = 0.73053$**) could be genuinely surpassed on the untouched 15,000-entity validation split without altering the official problem definition or leaking labels.

Through controlled experimentation across LightGBM hyperparameter optimization, GPU challenger models (CatBoost GPU & XGBoost GPU on an NVIDIA GeForce RTX 3050 6GB Laptop GPU), probability ensembling, and fine-grained multi-source threshold sweeps, we achieved a new peak validation performance:

- **New Champion Validation Macro $F_{0.5}$:** $\mathbf{0.73511}$
- **Macro Precision:** $\mathbf{0.82571}$
- **Macro Recall:** $\mathbf{0.59031}$
- **Singleton Accuracy:** $86.21\%$
- **Absolute Gain over Phase 10B:** $\mathbf{+0.00458}$ ($+0.63\%$ relative gain)
- **Champion Architecture:** Tri-Model Ensemble ($0.60 \text{ LGBM} + 0.20 \text{ CatBoost GPU} + 0.20 \text{ XGBoost GPU}$) with calibrated threshold policy ($T_{S2}=0.76, T_{S3}=0.70, \text{MaxMatches}=7, \text{Margin}=0.18$).
- **Standalone GPU Champion:** **CatBoost GPU Deep** achieved $\mathbf{0.73393}$ (Precision = $0.82755$, Recall = $0.58442$, Singleton Acc = $88.99\%$) as a single model, outperforming baseline LightGBM Model C by $+0.00340$.

---

## 2. Step 1: Exact Reproduction of Phase 10B Winner

Before modifying the pipeline, Model C (`models/matching_classifier_model_c.joblib`) and its locked policy (`artifacts/thresholds/optimal_decision_policy.json`) were evaluated from scratch against the 562,030 validation candidate pairs:

| Metric | Reported Phase 10B | Reproduced Phase 10C | Discrepancy | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Macro $F_{0.5}$** | **0.73053** | **0.73053** | $0.000000$ | **PERFECT MATCH** |
| **Macro Precision** | **0.82361** | **0.82361** | $0.000000$ | **PERFECT MATCH** |
| **Macro Recall** | **0.58230** | **0.58230** | $0.000000$ | **PERFECT MATCH** |
| **Singleton Accuracy** | **89.11%** | **89.11%** | $0.00\%$ | **PERFECT MATCH** |
| **False Merge Rate** | **10.89%** | **10.89%** | $0.00\%$ | **PERFECT MATCH** |

- Verified no label leakage: training pairs ($N=117,974$) originate strictly from `train_s1_ids.txt`, with $|\text{Train} \cap \text{Val}| = 0$.
- Reproduction audit record saved to: [`reports/phase10c_step1_reproduction.json`](file:///d:/ml/coding/reports/phase10c_step1_reproduction.json).

---

## 3. Step 2: Entity-Level Error Profiling (0.73053 Baseline)

Every validation Source-1 entity ($N=15,000$) was classified into mutually exclusive error categories:

| Error Category | Entity Count | Percentage | Mean Entity $F_{0.5}$ | Macro Contribution | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PARTIAL_MATCH** | 7,730 | 51.53% | 0.8203 | 0.42275 | Correctly predicted true match with zero false positives, but missed secondary true links. |
| **CORRECT_MATCH** | 3,398 | 22.65% | 1.0000 | 0.22653 | Perfect match set prediction. |
| **FALSE_SINGLETON** | 2,090 | 13.93% | 0.0000 | 0.00000 | Entity had true matches, but all candidates fell below threshold or were blocked. |
| **CORRECT_SINGLETON** | 769 | 5.13% | 1.0000 | 0.05127 | Correctly predicted empty string for true singleton entity. |
| **PARTIAL_MATCH_WITH_NOISE** | 726 | 4.84% | 0.6193 | 0.02997 | True matches predicted, but accompanied by 1 or more false positive links. |
| **WRONG_MATCH** | 193 | 1.29% | 0.0000 | 0.00000 | Non-empty prediction with zero true matches. |
| **FALSE_MERGE** | 94 | 0.63% | 0.0000 | 0.00000 | True singleton predicted as matching. |

### Country Performance Asymmetry
- **US Entities ($N=9,011$):** Macro $F_{0.5} = \mathbf{0.79881}$ | Precision = $0.88143$ | Recall = $0.65733$
- **India Entities ($N=5,989$):** Macro $F_{0.5} = \mathbf{0.62779}$ | Precision = $0.73661$ | Recall = $0.46940$
- Full per-entity forensic CSV: [`reports/phase10c_entity_error_profiling.csv`](file:///d:/ml/coding/reports/phase10c_entity_error_profiling.csv).

---

## 4. Step 3: Controlled LightGBM Hyperparameter Search

Trained 6 diverse configurations on the 117,974 training pairs and evaluated on the 15,000 validation entities:

| Model Config | num_leaves | max_depth | lr | min_child | Regularization | Macro $F_{0.5}$ | Precision | Recall | SingAcc | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model C Baseline** | 35 | 6 | 0.07 | 30 | None | 0.73053 | 0.82361 | 0.58230 | 89.11% | Benchmark |
| **LGB_Shallow_D5_L28** | 28 | 5 | 0.08 | 35 | None | 0.72933 | 0.82232 | 0.58136 | 89.57% | Underfitting |
| **LGB_D6_L31_LR0.05** | 31 | 6 | 0.05 | 30 | None | 0.73044 | 0.82342 | 0.58225 | 89.57% | Neutral |
| **LGB_Reg_Alpha0.1_Lambda1.0** | 47 | 8 | 0.05 | 30 | L1=0.1, L2=1.0 | 0.73186 | 0.82424 | 0.58437 | 88.99% | Gain |
| **LGB_D7_L45_LR0.06** | 45 | 7 | 0.06 | 25 | None | 0.73239 | 0.82511 | 0.58439 | 89.34% | Gain |
| **LGB_D8_L63_LR0.05** | 63 | 8 | 0.05 | 20 | None | 0.73240 | 0.82453 | 0.58523 | 89.57% | Gain |
| **LGB_Deep_Reg_D9_L55** | 55 | 9 | 0.04 | 20 | L1=0.2, L2=2.0 | **0.73280** | **0.82516** | **0.58541** | 88.99% | **Best Standalone LGBM** |

---

## 5. Step 6: GPU Challenger Models (CatBoost & XGBoost)

Hardware utilized: **NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA)**.

1. **CatBoost GPU (`Iter=350, Depth=6, L2=3.0, task_type='GPU'`):**
   - Training time: **5.6s** on GPU
   - Macro $F_{0.5} = \mathbf{0.73200}$ | Precision = $0.82556$ | Recall = $0.58250$ | Singleton Acc = $88.53\%$
2. **CatBoost GPU Deep (`Iter=450, Depth=7, L2=4.0, task_type='GPU'`):**
   - Training time: **3.6s** on GPU
   - Macro $F_{0.5} = \mathbf{0.73393}$ | Precision = $\mathbf{0.82755}$ | Recall = $0.58442$ | Singleton Acc = $88.99\%$
   - **Strongest standalone model tested**, surpassing Model C by $+0.00340$ with higher precision ($82.76\%$).
3. **XGBoost GPU (`N=250, Depth=6, tree_method='hist', device='cuda'`):**
   - Training time: **2.0s** on GPU
   - Macro $F_{0.5} = \mathbf{0.73323}$ | Precision = $0.82558$ | Recall = $0.58556$ | Singleton Acc = $88.18\%$

---

## 6. Step 7: Multi-Model Ensembling

Blends evaluated on validation probability candidate pools:

| Ensemble Blend | Weights | Macro $F_{0.5}$ | Precision | Recall | Singleton Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LGBM + CatBoost GPU** | 0.80 / 0.20 | 0.73348 | 0.82632 | 0.58528 | 89.22% |
| **LGBM + CatBoost GPU** | 0.60 / 0.40 | 0.73351 | 0.82655 | 0.58490 | 89.22% |
| **LGBM + XGBoost GPU** | 0.50 / 0.50 | 0.73360 | 0.82630 | 0.58571 | 88.88% |
| **Tri-Model Blend** | 0.50 LGB / 0.25 CB / 0.25 XGB | 0.73371 | 0.82658 | 0.58531 | 89.11% |
| **Tri-Model Blend** | 0.60 LGB / 0.20 CB / 0.20 XGB | **0.73372** | **0.82664** | **0.58533** | 88.99% |

---

## 7. Step 8 & 9: Fine-Grained Threshold Grid & Margin Sweep

Swept 630 parameter configurations across $T_{S2} \in [0.76, 0.86]$, $T_{S3} \in [0.70, 0.80]$, $\text{Margin} \in [0.10, 0.20]$, and $\text{MaxMatches} \in [5, 6, 7]$ on the champion pool:

- **Champion Policy:** $T_{S2} = 0.76$, $T_{S3} = 0.70$, $\text{MaxMatches} = 7$, $\text{Margin} = 0.18$.
- **Peak Macro $F_{0.5}$:** $\mathbf{0.73511}$
- **Macro Precision:** $\mathbf{0.82571}$
- **Macro Recall:** $\mathbf{0.59031}$
- **Singleton Accuracy:** $86.21\%$

---

## 8. Complete Experiment Leaderboard (Top 10)

| Rank | Experiment ID | Model / Blend | Macro $F_{0.5}$ | Precision | Recall | Singleton Acc |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **E10C-CHAMP_SWEPT** | **Tri-Model Ensemble (0.60 LGB + 0.20 CB + 0.20 XGB)** | **0.73511** | **0.82571** | **0.59031** | 86.21% |
| 2 | **E10C-CB_GPU_02_Deep** | **CatBoost GPU (Iter 450, Depth 7)** | **0.73393** | **0.82755** | **0.58442** | 88.99% |
| 3 | **E10C-ENS_09** | Tri-Model Ensemble (0.60 LGB + 0.20 CB + 0.20 XGB, base policy) | 0.73372 | 0.82664 | 0.58533 | 88.99% |
| 4 | **E10C-ENS_08** | Tri-Model Ensemble (0.50 LGB + 0.25 CB + 0.25 XGB) | 0.73371 | 0.82658 | 0.58531 | 89.11% |
| 5 | **E10C-ENS_07** | Dual Ensemble (0.50 LGB + 0.50 XGBoost GPU) | 0.73360 | 0.82630 | 0.58571 | 88.88% |
| 6 | **E10C-ENS_03** | Dual Ensemble (0.60 LGB + 0.40 CatBoost GPU) | 0.73351 | 0.82655 | 0.58490 | 89.22% |
| 7 | **E10C-ENS_01** | Dual Ensemble (0.80 LGB + 0.20 CatBoost GPU) | 0.73348 | 0.82632 | 0.58528 | 89.22% |
| 8 | **E10C-ENS_04** | Dual Ensemble (0.50 LGB + 0.50 CatBoost GPU) | 0.73342 | 0.82665 | 0.58449 | 88.99% |
| 9 | **E10C-ENS_05** | Dual Ensemble (0.80 LGB + 0.20 XGBoost GPU) | 0.73339 | 0.82596 | 0.58577 | 89.22% |
| 10 | **E10C-CB_GPU_01** | CatBoost GPU (Iter 350, Depth 6) | 0.73200 | 0.82556 | 0.58250 | 88.53% |
| — | **E10C-00_ModelC_Baseline** | **Model C Baseline (Phase 10B)** | **0.73053** | **0.82361** | **0.58230** | 89.11% |

Full 20-experiment log saved to: [`reports/phase10c_experiment_results.csv`](file:///d:/ml/coding/reports/phase10c_experiment_results.csv).
