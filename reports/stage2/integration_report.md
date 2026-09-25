# Stage-2 test inference: integration report

## Hardware
- CPU: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel (8 cores / 12 threads)
- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU, VRAM 6.0 GiB, CUDA (torch) 12.8
- RAM: 15.6 GiB

## Dataset
- Root: `D:\ml\data_orig\dataset` (clean copy; train_source1 verified free of NUL bytes)
- Test S1: 1,732,544   Test S2: 4,887,273   Test S3: 5,082,316

## Candidate generation
- Retrieval: `step2_retrieve.py --split test --queries all` (5-view GPU top-k 10/10/20/10/10), regenerated for this run (no full test cache existed locally); runtime 2943s France 259,452 queries 173s, India 809,986 queries 1686s, US 663,106 queries 1084s
- Normalized test records and IDF were reused from cache (test TSVs verified byte-identical to the clean dataset).
- Candidate pairs: 66,370,000 (scored by the model: 66,370,000); duplicate pairs: 0 in scoring, 0 in file

## Stage 2
- Model bundle: `D:\ml\ber_work\artifacts\experiments\stage2_test\models` = experiment stage2_001 variant '+ Number + Sibling', re-trained with identical code/data/seeds; validation macro F0.5 reproduced = 0.96444
- Features: 47 base + 19 street-number + 17 sibling = 83 (Stage 1 uses 66: base + number); names/order verified against the saved models
- Stage 1 = mean of 2 fold models (best iterations [492, 601]); Stage 2 best iteration 383; XGBoost device `cuda`
- Decision rule (fixed, from stage2_001, not re-tuned): {'rule': 'expF', 'param': 0.2, 'excl': False}
- Competition features: `matched` mode, 7 random Source-1 groups so test density matches the training sample density (13.6% of Source-1 entities).
- Inf values in features: 0; NaN is used by design (missing numbers/addresses, sibling features only for uncertain pairs) exactly as in training.

## Output
- Files: `D:\ml\ber_work\output_stage2\matching_results.tsv`, `D:\ml\ber_work\output_stage2\candidate_pairs.tsv`
- Test S1 rows: 1,732,544; final matches: 5,762,642 (S2 2,799,300, S3 2,963,342)
- Singletons: 91,821; single-match entities: 114,032; multi-match entities: 1,526,691

## Performance
- Stage-2 inference runtime: 1232s (load pairs 119.5s, features 758.7s, XGBoost 204.4s, decision 31.3s, writing 97.1s); retrieval 2943s
- Peak RAM (inference process): 9.4 GiB; peak device VRAM used: 2633 MiB (nvidia-smi, whole GPU)

## Integrity
- matching_duplicate_s1_rows: 0
- matching_missing_s1: 0
- matching_unknown_s1: 0
- matching_duplicate_ids_within_row: 0
- matching_invalid_prefix: 0
- matching_nonexistent_ids: 0
- matching_malformed_lists: 0
- candidate_duplicate_s1_rows: 0
- candidate_missing_s1: 0
- candidate_unknown_s1: 0
- candidate_duplicate_ids_within_row: 0
- candidate_invalid_prefix: 0
- candidate_nonexistent_ids: 0
- candidate_malformed_lists: 0
- final_matches_missing_from_candidates: 0
- Label leakage: test inference ran under an audit hook that aborts on any attempt to open a ground-truth file; no ground-truth path is referenced by the inference code.

## Official validator (`--check-ids`)
- Result: **PASS**

```
ML Challenge 2026 — submission validator
  test dir: D:\ml\data_orig\dataset\test
  required S1 entities: 1732544
  valid S2/S3 match IDs: 9969589
  matching_results.tsv: 1732544 rows (91821 empty, 1640723 non-empty).
  candidate_pairs.tsv: 1732544 rows (0 empty, 1732544 non-empty).

PASS — no blocking issues found. Safe to submit.
```
