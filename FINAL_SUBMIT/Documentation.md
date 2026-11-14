# Amazon ML Challenge 2026 — Business Entity Resolution: Approach Summary

**Team Name:** cloudwarrior
**Members:** Hemnath D, Ranjith K, SelvaSurya R, Lalith Kumar
**Best public leaderboard score:** 0.98288 (macro F0.5)

*Our answers to the four requested points. The detailed write-up is `Documentation_template.md` inside our submission zip.*

## Methodology Used

We split the task into three stages, because each one fails in a different way:

1. **Candidate generation (blocking)** — get every true match onto a shortlist for each Source-1 entity.
2. **Pair scoring** — give each shortlisted (entity, record) pair a calibrated match probability.
3. **Set decision** — turn those probabilities into a final match set, tuned for macro F0.5.

Macro F0.5 rewards precision more than recall, so throughout we preferred being sure over being complete. One measurement shaped the whole design: the **test set has far more unclaimed, look-alike records than the training set** (about 40% vs 26%). We recreate that gap during training by leaving 19% of entities out of the "who else claims this record" context, which kept our offline holdout score (0.98746) honest about the leaderboard (0.98288).

We used the challenge data only — no external lookups. **All training and inference was done on our own laptop** (NVIDIA RTX 3050 Laptop GPU with 6 GB, Intel i5-13420H, 16 GB RAM), with no cloud compute.

## Candidate Generation / Blocking Strategy

Instead of one blocking key, we take the **union of five complementary channels**, run over several normalized "views" of each name and address (transliterated, legal-suffix-stripped, phonetic skeleton, plus flags for the data's distractor tricks such as digit-for-letter swaps and legal-form traps):

- **Forward lexical** — hashed character n-gram TF-IDF, randomly projected, exact GPU cosine top-k in 5 views (name, address, name+address, skeleton, skeleton+address).
- **Reverse lexical** — each Source-2/3 record looks up its nearest Source-1 entities.
- **Neural** — a fine-tuned `multilingual-e5-small` bi-encoder (MIT), searched in both directions, for semantic and cross-script matches.
- **Second hop** — records close to an entity's most confident candidates.
- **Name-only keys** — exact name/skeleton keys for records that have no address.

On the same validation entities this raised candidate recall from **0.970** (our earlier forward-only pipeline) to **0.9937** — the change that moved us off a 0.975 plateau. It costs about 47–59 candidates per entity instead of ~40; `candidate_pairs.tsv` is included, and each channel is a separate pass that can be switched off for a smaller candidate budget.

## Model Architecture and Feature Engineering

**135 features per pair**, grouped by the mistake each group prevents: retrieval scores and ranks; a **competition/exclusivity context** (how strongly the record's *best rival* entity claims it — our key anti-distractor signal); rapidfuzz string similarities; 19 house-number features; legal-form, name-frequency, IDF word-difference, containment and missingness features; and channel plus neural-similarity features.

**Model stack**, each stage correcting the one before:

- **Stage 0** — XGBoost over the whole candidate graph, so the competition features can be computed without leaking labels.
- **Stage 1** — XGBoost (2-fold out-of-fold) on all 135 features. Holdout F0.5 **0.98598**.
- **Stage 2** — XGBoost plus "sibling" agreement features, fed only out-of-fold probabilities.
- **Stage 3** — a fine-tuned `multilingual-MiniLM-L12` cross-encoder (MIT) re-reads the raw text of borderline pairs, and an XGBoost fuses its score in. Holdout F0.5 **0.98746**.

**Decision:** a probability threshold with record exclusivity (each record kept only for its single best entity), chosen on validation and confirmed once on an untouched holdout.

**Final leaderboard entry (0.98288):** the average of two independently trained runs, both trained on the laptop — 0.6 × the pipeline above plus 0.4 × our earlier, simpler pipeline (holdout 0.98361) — with exclusivity and a 0.78 threshold. The two runs make different mistakes, so averaging them ranks true matches better (+0.0013 on validation at equal strictness).

## Any other relevant information about our approach

- **Reproducible and checkpointed:** one config file per run (`config_laptop.json` is the exact setup), fixed seeds, and runs resume after interruption. A small script rebuilds the final file from the two runs' saved test probabilities and reproduces the submitted file byte for byte.
- **Leakage guard:** test inference stops if any code tries to read a ground-truth file, and thresholds are only ever chosen on validation.
- **Licenses and size:** XGBoost (Apache-2.0); multilingual-e5-small and Multilingual-MiniLM-L12 (MIT, about 118M parameters each) — far under the 8B limit.
- **Score progression:** 0.943 → 0.975 (feature engineering) → **0.98288** (better blocking plus the two-run ensemble). The remaining gap is about retrieval recall and model capacity, not threshold tuning.
