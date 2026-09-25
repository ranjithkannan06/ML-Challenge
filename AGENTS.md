# AGENTS.md — Amazon ML Challenge 2026 Guidelines

## 1. Project Purpose & Scope
This project tackles the Amazon ML Challenge 2026 Business Entity Resolution Problem (Source 1 → Source 2/Source 3 multi-source entity matching).
The project follows a strict phased engineering approach:
- [x] **Phase 1**: Dataset Discovery, Inspection & Data Audit (Completed)
- [x] **Phase 2**: Problem Formulation & Validation Strategy (Completed)
- [x] **Phase 3**: Baseline Solution (Completed — Benchmark $F_{0.5} = 0.19370$)
- [x] **Phase 4**: Normalization Pipeline (Completed)
- [x] **Phase 5**: High-Recall Blocking (Completed — Enhanced $F_{0.5} = 0.55009$)
- [x] **Phase 6**: Pair Features Engineering (Completed — 31 intrinsic features)
- [x] **Phase 7**: Matching Model (Completed — LightGBM baseline $F_{0.5} = 0.56114$)
- [x] **Phase 8**: Threshold + Decision (Completed — Calibrated peak $F_{0.5} = 0.59005$)
- [x] **Phase 9**: Singleton + Multi-Match (Completed — Calibrated peak $F_{0.5} = 0.59098$)
- [x] **Phase 10**: Blocking Recall Recovery + Hard-Negative Forensic Analysis (Completed — Blocking recall lifted to 75.34%)
- [x] **Phase 10B**: Hard-Negative-Aware Matching + Hybrid Retrieval (Completed — BREAKTHROUGH: Macro $F_{0.5} = \mathbf{0.73053}$, Precision $= 0.82361$, Recall $= 0.58230$)
- [x] **Phase 10C**: Fine-Tuned Matching Optimization (Completed — GPU Challenger CatBoost Deep $F_{0.5} = \mathbf{0.73393}$, Tri-Model GPU Ensemble $F_{0.5} = \mathbf{0.73511}$)
- [x] **Phase 11**: Scaled Partitioned Test Inference Pipeline (Completed — 1,732,544 test S1 entities processed across France, US, India; 3,839,255 matches; 307,644 singletons; 100% official validation PASS)
- [x] **Phase 12**: Submission Packaging & Final Verification (Completed — `scripts/package_submission.py`, `Antigravity_ER_Team_submission.zip` & `submission.zip` verified)
- [ ] **Phase A**: Country-Tuned Thresholds + Global 1-to-1 Target Dedup -> scripts/run_phase_a_submit.py (In Progress - Expected 0.745-0.760)
- [ ] **Phase B**: Phonetic + Postal + TF-IDF Features + Tri-Model GPU Ensemble -> scripts/run_phase_b_retrain.py (Planned - Expected 0.780-0.825)
- [ ] **Phase C**: MiniLM FAISS Semantic Blocking -> scripts/run_phase_c_semantic_blocking.py (Planned - Expected 0.850-0.90+)

> **CRITICAL RULE**: Never skip a phase without explicit user instructions. Follow the phased competition discipline strictly.

---

## 2. Authoritative Dataset Rules
1. **Original Challenge Resource is Strictly READ-ONLY**:
   - Location: `d:\ml\student_resource`
   - Never modify, overwrite, move, or delete any file in `student_resource`.
   - All code, scripts, configurations, and artifacts reside strictly in `d:\ml\coding`.
2. **No External Augmentation**:
   - Do NOT use Google Search, Google Maps, business directories, commercial entity-resolution APIs, geocoding APIs, government databases, or external knowledge.
   - Do NOT augment the dataset with external info.
3. **Tab Separation Enforcement**:
   - All dataset files are `.tsv` files.
   - Always read and write using `sep="\t"`.
   - Never use comma-separated parsing as addresses and match lists contain commas.
4. **Preserve Raw Values**:
   - Preserve original string formatting without aggressive early coercion or silent loss.
   - Distinguish empty strings (`""`), whitespace-only strings, and null/NaN.
5. **Metric Strictness**:
   - Macro-Averaged $F_{0.5}$ per Source 1 entity:
     $$F_{0.5} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}$$
   - Singletons must score 1.0 on empty prediction, 0.0 on false merge.

---

## 3. Directory Layout
```
D:\ml\coding\
│
├── src\
│   └── business_entity_resolution\
│       ├── __init__.py
│       ├── data_loader.py          # Data ingestion and schema checks
│       ├── normalization.py        # Multilingual & cross-country normalization
│       ├── blocking.py             # Multi-view union blocking engine
│       ├── features.py             # 37-dimensional C-accelerated feature extractor
│       ├── classifier.py           # Gradient boosted & ensemble classifiers
│       ├── decision.py             # Source-specific & margin decision logic
│       ├── eda.py                  # Audit utilities
│       ├── metrics.py              # Official F_0.5 metric & singletons
│       └── splitting.py            # Leak-free entity stratification
│
├── scripts\
│   ├── run_test_inference_partitioned.py  # Phase 11 scaled test inference
│   ├── package_submission.py              # Phase 12 automated packaging & validation
│   ├── run_phase10c_experiments.py        # Phase 10C fine-tuning & ensemble suite
│   ├── reproduce_phase10b_winner.py       # Phase 10B baseline verifier
│   └── create_validation_split.py         # Phase 2 split script
│
├── output\
│   ├── matching_results.tsv        # Scored test matches (1,732,545 lines)
│   └── candidate_pairs.tsv         # Test candidate pool (1,732,545 lines)
│
├── submission\
│   ├── Antigravity_ER_Team_submission.zip # Official packaged submission
│   └── submission.zip                     # Standard mirror
│
├── reports\                        # Comprehensive phase reports (Phase 1 to 12)
├── models\                         # Production joblib model artifacts
└── requirements.txt
```

---

## 4. Execution & Verification Commands
- **Run Unit Tests**: `python -m unittest discover tests`
- **Run Phase 10B Reproduction**: `python scripts/reproduce_phase10b_winner.py`
- **Run Phase 10C GPU Optimization**: `python scripts/run_phase10c_experiments.py`
- **Run Full Test Inference**: `python scripts/run_test_inference_partitioned.py`
- **Run Submission Packaging & Audit**: `python scripts/package_submission.py`
- **Run Official Submission Validator**: `python student_resource/utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir student_resource/dataset/test`
│
├── notebooks\
│   ├── 01_eda.ipynb                # Phase 1 notebook
│   └── 02_problem_formulation.ipynb# Phase 2 notebook
│
├── artifacts\
│   ├── eda\                        # Audit artifacts
│   └── splits\                     # Standardized validation split
│
├── config\
│   └── local.yaml
│
├── tests\
│   ├── test_data_loader.py
│   ├── test_metrics.py
│   └── test_splitting.py
│
├── requirements.txt
├── README.md
└── AGENTS.md
```

---

## 4. Execution & Verification Commands
- **Run Unit Tests**: `python -m unittest discover tests`
- **Run Phase 1 Audit**: `python scripts/run_eda.py`
- **Generate Split**: `python scripts/create_validation_split.py`
