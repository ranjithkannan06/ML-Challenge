# ML Challenge 2026: Business Entity Resolution Solution Documentation

**Team Name:** cloudwarrior
**Members:** Hemnath D, Ranjith K, SelvaSurya R, Lalith Kumar
**Submission Date:** September 2026
**Primary Metric:** entity-level macro F0.5 on an untouched holdout of 40,000 training entities = **0.98746** (single best model)
**Public leaderboard (final submission):** **0.98288**

---

## 1. Executive Summary

We match every Source 1 business to its Source 2/3 records in three steps:

1. **Candidate generation.** Instead of relying on one blocking method, we combine five: a GPU nearest-neighbour search over character n-gram vectors in five views, the same search run in reverse (records looking for businesses), a fine-tuned multilingual neural retriever, a "second hop" through confident matches, and exact name keys for records with no address. Together they put **99.37% of all true matches** into the candidate set, up from 97.0% with the n-gram search alone.
2. **Matching.** A stack of GPU XGBoost models over 135 pair features, finished by a small multilingual cross-encoder that re-reads the raw text of the borderline pairs.
3. **Decision.** A rule that turns probabilities into a final match set per business, chosen on validation to maximise the official macro F0.5.

Our final submission averages two independently trained runs of the pipeline. That blend scored **0.98288** on the public leaderboard.

Three properties of the data drove the design:

- **The noise is mostly character-level.** It includes typos, look-alike digits (`Coasta1`, `5ur`), website forms of names (`eyecenter.com`) and names written in Indian scripts. Character n-grams, a phonetic skeleton and a multilingual neural encoder absorb it.
- **Every Source 2/3 record belongs to at most one Source 1 business.** This holds for all 7.6M training matches, so we turned it into "competition" features: for each pair, how strongly does the *strongest rival* business claim the same record?
- **The test set has more unclaimed look-alike records than the training set.** About 40% of test records have no true owner, against 26% in training. We reproduce that during training by hiding 19% of businesses from the competition context, so the model learns to be careful rather than eager.

We used only the provided data: no external lookups, geocoding or business databases. **All training and inference was done on our own laptop**: an NVIDIA RTX 3050 Laptop GPU with 6 GB, an Intel i5-13420H and 16 GB of RAM, with no cloud compute.

## 2. Methodology

### 2.1 Problem analysis

- **Size:** 2.2M training and 1.73M test Source 1 businesses, and about 10M Source 2/3 records in each split (for example 5.03M Source 2 and 5.29M Source 3 in training). 89% of businesses have two or more matches (3.5 on average), and 5.6% have none.
- **Noise:**
  - Typos and inserted characters, re-ordered tokens, duplicated words, changed legal suffixes and trade names.
  - Junk tokens such as `(ID: 84609)`, `M/s`, `>>`, `N/A` and `NULL`.
  - About 15% of Indian names are written in Devanagari, Tamil, Bengali or other Indian scripts.
  - Addresses have missing or re-ordered parts, state names in Indian scripts, street numbers with leading zeros or truncated digits, and CDP/CITY suffixes.
- **Decoys:** look-alike records at the same street with near-identical names, usually with a changed street number or a switched legal form (`LLP` vs `Pvt Ltd`, `LP` vs `Inc`). These make precision, not recall, the hard part of the problem, which suits the precision-weighted F0.5.
- **Open-set country:** the test set adds France, which does not appear in training. No step branches on country. Country is used only to restrict the search, never as a model feature.

### 2.2 Normalization (`ber/text.py`, `ber/extras.py`, `src/prepare.py`)

Every name and address is turned into several "views", so that different kinds of noise are handled by different representations.

- **Name:**
  - Transliterate to ASCII.
  - Strip IDs, domains, titles and legal forms: English, French, and transliterated forms such as `praaivett limittedd`.
  - Repair look-alike digits inside words (`0→o`, `1→l`, `5→s`) and remove repeated words.
  - Keep the legal-form class and a set of surface flags (ID suffix, web domain, brackets, capitals, Indian script, digit substitutions) as separate signals, because the decoys are built from exactly these changes.
- **Phonetic skeleton:**
  - Merge digraphs (`ph→f`, `sh→s`, …) and similar consonants (`c/k/q`, `s/z/j/x`, `v/w/b`).
  - Drop vowels and collapse repeated letters.
  - Both `स्टार एंटरप्राइजेज` and "Star Enterprises" become `str ntrprs`.
- **Address:**
  - Drop state names written in Indian scripts.
  - Standardise abbreviations (street/saint→`st`, `rue`, `blvd`, …) and US state names.
  - Strip leading zeros, remove unit/suite/CDP markers and repeated words.
  - Keep the house number and every other number separately.
  - Flag missing components explicitly.

### 2.3 How we validated

Businesses (not pairs) are split into four disjoint groups (`ber/sets.py`):

| Group | Size | Use |
|---|---|---|
| Fit | 150,000 | trains the models |
| Validation | 40,000 | chooses thresholds and decision rules |
| Holdout | 40,000 | scored once, never used for any choice |
| Auxiliary | 150,000 | used only to fine-tune the neural retriever and the cross-encoder |

Because the split is by business, nothing about an evaluated business is seen during training. Across all our submissions, the leaderboard landed 0.005–0.008 below the holdout score, so we trusted the holdout as our guide.

## 3. Candidate Generation (Blocking)

**Vectors (`ber/hashing.py`, `ber/vectors.py`):**

- Each field is hashed into 2^19 binary character n-gram features: name 2–4-grams, address 3–4-grams, skeleton 1–3-grams, all word-bounded.
- The features are IDF-weighted and L2-normalised, then projected on the GPU with a fixed, seeded Gaussian random matrix to dense unit vectors of 256/256/128 dimensions.

**The five channels (`src/retrieve.py`, `src/neural.py`, `src/candidates.py`, `ber/topk.py`):**

| Channel | What it does | Why we added it |
|---|---|---|
| Forward n-gram search | For each business: exact cosine top-k per country over all records, in five views. We keep the top 10 by name, 10 by address, 20 by (name+address)/2, 10 by skeleton and 10 by (skeleton+address)/2. | The backbone: fast and precise. |
| Reverse n-gram search | For each record: its top 2 businesses by the combined view and its top 1 by name. | Recovers records that are one of many look-alikes for a business, but clearly point back to it. |
| Neural retriever | `multilingual-e5-small` (MIT), fine-tuned on auxiliary businesses with a contrastive loss (in-batch plus mined hard negatives). Exact top-10 per business and top-2 per record. | Catches semantic and cross-script matches that character n-grams miss. |
| Second hop | Records nearest to each business's most confident forward candidate. | A record that looks like a known match is often a match itself. |
| Name-only keys | Exact normalised-name and skeleton keys, for records without an address. | The address-based views have nothing to work with for these records. |

The channels are merged and de-duplicated. Every pair records which channels found it, and its similarity scores are recomputed in every view.

**Recall on the 40,000 validation businesses:**

| Blocking | Pair recall | Mean candidates / business |
|---|---|---|
| Earlier exact-key blocking (7 key types) | 66.2% | 37.5 |
| Forward n-gram search, five views (our earlier pipeline) | 97.0% | about 40 |
| **All five channels (final)** | **99.37%** (India 99.23%, US 99.47%) | 47–59 |

For example, on the Indian training data the channels contribute 36.4M forward pairs, 17.1M neural pairs, 10.5M reverse pairs, 5.3M second-hop pairs and 0.24M name-key pairs. After de-duplication that is 49.3M pairs, or 55.8 per business.

**The size trade-off.** The union costs about 20–40% more candidates than the forward search alone. We accepted that because the recall it buys (+2.4 points) is worth far more under F0.5. Each channel is a separate pass that can be switched off if a smaller candidate budget is preferred.

`candidate_pairs.tsv` contains exactly this union: every pair the model scores.

## 4. Matching Model

### 4.1 Features (135 per pair; `ber/pairs.py`, `ber/strfeat.py`, `ber/numfeat.py`, `ber/genfeat.py`, `ber/competition.py`)

- **Retrieval signals:**
  - Cosine similarities in all five views and the pair's rank in each view.
  - How many views found the pair.
  - The gap to the business's best candidate, and the number of strong candidates.
- **Channel signals (11):**
  - Which of the five channels found the pair.
  - The reverse rank, the second-hop score, and the neural similarity and ranks in both directions.
- **Competition / exclusivity (7).** A first XGBoost (stage 0) scores every pair in the whole candidate graph. Then, for each pair, we measure the probability margin to the best *rival* business for the same record, the pair's rank among the businesses competing for that record, and how many compete. This is our strongest weapon against decoys.
- **String similarities (rapidfuzz):**
  - Name: ratio, token-set, token-sort, partial, Jaro-Winkler, and ratio with spaces removed.
  - Skeleton: ratio and token-set.
  - Address: token-set, token-sort and partial.
- **House numbers (19):** whether the first and other numbers agree, digit edit distance, truncation and leading-zero patterns, and number counts. These are aimed squarely at the "same street, changed number" decoys.
- **Legal form and name statistics:**
  - Legal-form agreement.
  - How common the name is.
  - IDF-weighted word differences for name and address.
  - Directional containment (one name inside the other).
  - Missing-field flags.

### 4.2 Model (`ber/modeling.py`, `ber/sibling.py`, `ber/crossenc.py`, `src/train.py`, `src/ce_stage.py`)

Four stages, each correcting the one before it. The gradient-boosted stages all use XGBoost with GPU histogram trees (Apache-2.0): depth 9, learning rate 0.08, subsample and column-sample 0.8, and early stopping on 10% of the *training* businesses, never on validation.

| Stage | What it adds | Validation F0.5 |
|---|---|---|
| Stage 0 | Scores the full candidate graph (out-of-fold), only to compute the competition features | — |
| Stage 1 | 2-fold out-of-fold XGBoost over all 135 features; 7.66M training pairs, 517k of them true matches | 0.98409 |
| Stage 2 | Adds 19 "sibling" features (does this candidate agree with the business's other confident candidates?), built only from out-of-fold stage-1 probabilities | 0.98554 (holdout 0.98598) |
| Stage 3 | A fine-tuned `Multilingual-MiniLM-L12` cross-encoder (MIT) re-reads the raw name and address text of the uncertain pairs and each business's top candidates; an XGBoost fuses its score with everything else | **0.98799 (holdout 0.98746)** |

The cross-encoder was fine-tuned for 15 minutes on 1M text pairs from the auxiliary businesses, with 8 hard negatives per business. It scores only the pairs whose stage-1 probability is between 0.005 and 0.995, plus each business's top 3. The easy pairs never need it.

### 4.3 Decision policy (`ber/decide.py`)

Two rules are compared on validation using the exact official metric (per-business F0.5, businesses with no match included):

1. **Probability threshold**, from 0.30 to 0.95.
2. **Expected-F0.5 set selection:** for each business, sort candidates by probability and choose the k (including k = 0) that maximises the expected F0.5, 1.25·TP / (1.25·TP + 0.25·FN + FP), with TP estimated from the probabilities.

Before selection, each Source 2/3 record is kept only for the business that claims it most strongly (hard exclusivity). A threshold of 0.75 with exclusivity won on validation for our best model.

### 4.4 Final submission: a two-run ensemble

Both runs were trained on our laptop:

- **Run A (weight 0.6):** the full pipeline above. Holdout 0.98746.
- **Run B (weight 0.4):** our earlier pipeline, trained a day before. It uses the forward search only, a smaller feature set, the same stage-2 and cross-encoder design, and reached holdout 0.98361.

We average the two runs' calibrated probabilities pair by pair. A pair that Run B never scored keeps Run A's probability. Then we apply exclusivity and a threshold of 0.78, chosen so the final file keeps the same number of matches as our best single-model submission. The two runs make different mistakes, so the average ranks true matches better: at equal strictness it gained about +0.0013 on validation.

## 5. Results & Error Analysis

### 5.1 Progression

| Stage | Validation F0.5 | Holdout F0.5 | Precision | Recall | Leaderboard |
|---|---|---|---|---|---|
| Earlier pipeline: exact-key blocking + LightGBM | 0.735 | — | 0.826 | 0.590 | 0.709 |
| Five-view n-gram blocking + XGBoost + sibling stage | 0.9644 | — | — | — | 0.943 |
| + legal-form, name-frequency, word-difference features | 0.9771 | — | — | — | — |
| + MiniLM cross-encoder (100k businesses) | 0.9818 | — | — | — | 0.9745 |
| Earlier pipeline at full scale (= Run B) | 0.98400 | 0.98361 | 0.9975 | 0.9590 | 0.975 |
| Five-channel blocking + competition features, stages 1–2 | 0.98554 | 0.98598 | 0.9953 | 0.9696 | — |
| + cross-encoder (= Run A) | 0.98799 | **0.98746** | 0.9972 | 0.9718 | 0.981 |
| Run A with a stricter threshold of 0.85 | — | — | — | — | 0.98123 |
| **Final: Run A + Run B blend** | — | — | — | — | **0.98288** |

By country, Run A's holdout F0.5 is 0.9871 for India and 0.9886 for the US. France has no training labels, so it has no holdout score.

### 5.2 Error analysis

- **Where the points went before the new blocking.** Oracle ablations on our 0.984 model showed three sources of loss:
  - **Matches the blocking never found:** about 0.9 F0.5 points, the largest share.
  - **Matches the model missed:** about 0.4 points. 69% of these were records with an empty address.
  - **False matches:** about 0.2 points.
  The five-channel blocking was built to attack the first item, and it cut the blocking misses on validation from 3.0% of true pairs to 0.6%.
- **What remains.** Our best model's precision is 0.997 but its recall is 0.972. Most of the remaining loss is true matches the model rejects: heavy transliterations (`laiph sev ph nntteess` = "life seven foundation"), unrelated trade names, and records with an empty or truncated address.
- **Threshold behaviour on the test set.** Raising the threshold from 0.75 to 0.85 lowered validation F0.5 slightly but *raised* the leaderboard score, from 0.981 to 0.98123. Raising it further to 0.90 lowered it again, to 0.98098. This confirms that the test set has more decoys than training, and that 0.85 is close to its best strictness for a single model.

## 6. Conclusion

Blocking recall was the ceiling of every version we built. The biggest jumps came from letting more true matches reach the model:

- from 66% to 97% by replacing exact keys with GPU nearest-neighbour search over character n-grams and a phonetic skeleton;
- from 97% to 99.4% by combining five complementary channels, including a fine-tuned multilingual neural retriever.

On top of that, features that exploit the one-owner-per-record structure let the models keep precision near 0.997, and a small cross-encoder and a two-run ensemble took us from 0.975 to 0.98288.

The pipeline is country-agnostic: France is handled by the same normalization and features. It is deterministic (seeded projections and samples), checkpointed so it resumes after any interruption, and it ran end to end on a 6 GB laptop GPU.

With more time, the next gains would come from recall inside the candidate set: a stronger or second cross-encoder, a larger neural retriever, and training on more businesses.

---

## Appendix

### A. Code structure

```
code/business_entity_resolution/
├── README.md                    # exact reproduction steps
├── requirements.txt             # pinned versions (as installed on our laptop)
├── run_pipeline.py              # one-command entry point
├── config_laptop.json           # the exact configuration of Run A
├── make_blend_submission.py     # blends Run A + Run B into the final matching_results.tsv
├── model/multilingual_minilm/   # cross-encoder tokenizer and config (weights: see README)
├── src/
│   ├── ber/                     # library: text, extras, hashing, vectors, topk, search, pairs, strfeat, numfeat,
│   │                            #   genfeat, context, competition, sibling, biencoder, crossenc, modeling, decide, sets
│   ├── run_overnight.py         # phase runner (check → prepare → retrieve → neural → candidates → features →
│   │                            #   train → cross-encoder → infer → verify → package)
│   ├── prepare.py               # normalization
│   ├── retrieve.py              # forward five-view GPU search (train and test)
│   ├── neural.py                # neural retriever: fine-tune and encode
│   ├── candidates.py            # reverse, neural, second-hop and name-key channels + union
│   ├── features.py              # 135 pair features, stage 0, competition features
│   ├── train.py                 # XGBoost stages 1-2 + decision-rule selection
│   ├── ce_stage.py              # cross-encoder stage 3
│   ├── infer.py                 # test scoring → output TSVs
│   ├── verify.py                # integrity checks + official validator
│   └── splits/val_s1_ids.txt
└── earlier_run/                 # Run B: our earlier pipeline (source, config, README)
```

### B. Compliance

- No external data, APIs, geocoding or internet lookups; only the provided train and test files. Test inference stops if any code path tries to open a ground-truth file.
- Models, all permissively licensed and far below 8B parameters:

  | Model | License | Parameters |
  |---|---|---|
  | XGBoost | Apache-2.0 | — |
  | intfloat/multilingual-e5-small | MIT | 118M |
  | microsoft/Multilingual-MiniLM-L12-H384 | MIT | 118M |

  The random-projection vectors are computed from the provided data only.
- Country is treated as an open set. Every test Source 1 business appears exactly once in both output files, and every matched ID also appears in `candidate_pairs.tsv`. Both files pass the official validator.
- The final `matching_results.tsv` is identical to the file uploaded to the leaderboard. `make_blend_submission.py` rebuilds it byte for byte from the two runs' saved test probabilities.
