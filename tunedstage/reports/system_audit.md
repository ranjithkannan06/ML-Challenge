# System audit (2026-09-26)

## Data (clean copy `D:\ml\data_orig\dataset`; the local `student_resource` train_source1 is corrupted)

| Split | Source 1 | Source 2 | Source 3 | Countries |
|---|---|---|---|---|
| train | 2,206,821 | 5,034,616 | 5,285,603 | India, US (no France) |
| test | 1,732,544 | 4,887,273 | 5,082,316 | India, US, France |

Each S2/S3 record belongs to at most one S1 entity; a matched S1 entity has on average 3.66 true records.
Validation: fixed entity-level split `splits/val_s1_ids.txt` (10% of train Source 1).

## Pipeline (champion = Stage 2, val 0.96444, public LB 0.943)

| Step | Module | Notes |
|---|---|---|
| Normalization | `ber/text.py` | unidecode, legal-suffix removal, leet fix, phonetic skeleton, address canonicalization |
| Retrieval | `step2_retrieve.py`, `ber/search.py`, `ber/vectors.py` | hashed char n-gram TF-IDF -> random projection, exact GPU top-k in 5 views (name 10, address 10, combined 20, skeleton 10, skeleton+address 10); ~38 candidates/entity; recall 97.0% |
| Pair features | `ber/pairs.py`, `ber/strfeat.py`, `ber/featurize.py` | 47 base: retrieval scores/ranks, exclusivity (competition) context, rapidfuzz string similarities |
| Stage A | `ber/numfeat.py` | 19 house/street-number features |
| Stage 1 | XGBoost (2 out-of-fold models) | |
| Stage B | `ber/sibling.py` | 17 sibling features from out-of-fold stage-1 probabilities |
| Stage 2 | XGBoost | |
| Decision | `ber/decide.py` | expected-F0.5 top-k per entity (floor 0.2) |

## Known weaknesses (measured)

- **Normalization discards evidence.** Legal forms are stripped, but legal-form conflicts account for 21% of wrong matches. Name flags (id suffix, domain, '#') are also lost.
- **Empty candidate addresses.** They cause 35% of missed matches (miss rate 46.5% vs 2.8%).
- **Retrieval recall is 97.0%.** 2,536 validation true pairs are never retrieved. Retrieving 2× more candidates adds only 0.5 points of recall.
- **Training data is small.** The model is trained on 100k of 2.2M entities, and the learning curve adds only +0.0023 per doubling.
- **Exclusivity features are approximated at test time.** Training used 13.6% retrieval density, so test inference simulates it with 7 random groups.
- **Validation–leaderboard gap is −0.021.** It is most likely France (15% of test, no labels).

## v3 work so far

New features took validation from 0.96444 to **0.97713** on the same data and seeds (experiment `v3_feature_test`): legal form, name frequency, IDF token difference, name flags and sibling legal-form agreement. The package `D:\ml\A1000` runs v3 at full density with 300k entities and a cross-encoder.
