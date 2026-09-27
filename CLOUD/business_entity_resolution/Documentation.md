# Business Entity Resolution: methodology (team cloudwarrior)

## Problem framing

For every Source-1 entity, find the subset of Source-2 / Source-3 records that describe the same business: zero, one or many.

Each record belongs to at most one Source-1 entity. The metric is macro F0.5 per Source-1 entity, singletons included. The pipeline therefore has three layers:
1. Retrieval: maximize candidate recall.
2. Pair scoring: calibrated match probabilities.
3. Set decision: optimize expected F0.5 per entity.

Only challenge data is used. There are no external lookups, geocoding or business databases.

## Layer 0: multi-view normalization

**Names:**
- raw text
- Unicode-transliterated, lowercased, legal-suffix-free normalized text
- phonetic skeleton
- legal form class (Pvt Ltd, LLP, LLC, Inc, SARL, SASU…)
- surface flags: ID suffix, web domain, '#', brackets, capitals, Indic script, digit-for-letter substitutions

**Addresses:**
- normalized, with abbreviations unified
- house number and all numbers
- explicit missing flags

## Layer 1: candidate generation (union of channels)

| Channel | Method |
|---|---|
| 1a Forward lexical | Hashed char n-gram TF-IDF, randomly projected, exact GPU cosine top-k in 5 views: name, address, name+address, skeleton, skeleton+address |
| 1b Reverse lexical | Each S2/S3 record retrieves its top Source-1 entities (combined views top-2, name and address top-1) |
| 1c Neural | multilingual-e5-base (MIT), fine-tuned with InfoNCE on training pairs from auxiliary entities (in-batch and mined hard negatives); exact GPU top-k in both directions |
| 1d Second hop | Records nearest to each entity's two best forward candidates |
| 1e Name-only | Exact normalized-name and skeleton keys for records without an address |

The union is deduplicated. Every pair gets channel flags and recomputed similarity scores.

## Layer 2: pair scoring

- **Features (135):**
  - retrieval scores and ranks
  - exclusivity context: how strongly each Source-1 claims a record vs its competitors
  - rapidfuzz string similarities
  - house-number agreement (19)
  - legal form, name frequency, IDF-weighted word differences for name and address, directional containment, missingness
  - channel flags and neural similarity (11)
  - probability competition (7): a stage-0 model scores every pair of the full candidate graph; each pair sees the best competing Source-1's probability for the same record
- **Stage 1:** XGBoost, 2 out-of-fold models.
- **Stage 2:** XGBoost with sibling features (agreement of a candidate with the entity's confident candidates). Only out-of-fold probabilities are used.
- **Stage 3:** cross-encoders fine-tuned on auxiliary entities score the uncertain and top-ranked pairs:
  - Multilingual-MiniLM-L12, MIT
  - mDeBERTa-v3-base, MIT

  An XGBoost fuses their scores.

## Layer 3: set decision

- **Rule choice:** made on the validation entities only, from a sweep. Options are a probability threshold, or expected-F0.5 top-k selection per entity, each with or without record exclusivity (every record kept only for its highest-probability entity).
- **Holdout:** the chosen rule is applied once to an untouched holdout.

## Validation

- **Entity-level split:** fit, validation, holdout and auxiliary sets are disjoint.
- **Test-like training context:** 19% of training Source-1 entities are removed from the context, so the share of unclaimed records matches the test set (40% vs 26%).
- **Leakage guard:** test inference aborts if anything tries to open a ground-truth file.

## Models and licenses

| Model | License | Parameters |
|---|---|---|
| XGBoost | Apache-2.0 | – |
| intfloat/multilingual-e5-base | MIT | 278M |
| microsoft/Multilingual-MiniLM-L12-H384 | MIT | 118M |
| microsoft/mdeberta-v3-base | MIT | 280M |

All are well under the 8B limit.
