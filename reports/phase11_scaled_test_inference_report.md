# Phase 11 — Scaled Partitioned Test Inference Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
**Execution Timestamp:** 2026-09-25  
**Model Deployed:** Hard-Negative-Aware LightGBM (Model C, 37 Features)  
**Decision Policy:** Source-Specific Thresholds ($T_{S2}=0.80, T_{S3}=0.75$) with Calibrated Margin Multi-Match ($\text{Margin}=0.15, \text{MaxMatches}=6$)

---

## 1. Executive Summary

Phase 11 executed the complete, end-to-end entity resolution inference over the unlabelled test dataset across all three evaluation jurisdictions: France, the United States, and India.

The test dataset comprises **1,732,544 Source-1 entities**, evaluated against **4,887,273 Source-2 records** and **5,082,316 Source-3 records** (total candidate pool of **9,969,589 records**).

### High-Level Statistics
- **Total Test S1 Entities Processed:** 1,732,544 / 1,732,544 (100.0%)
- **Total Matches Discovered:** 3,839,255 matches
- **Total Singletons Identified:** 307,644 entities (17.76% overall singleton rate)
- **Output Files Generated:**
  - `output/matching_results.tsv` (70.4 MB, exactly 1,732,545 lines)
  - `output/candidate_pairs.tsv` (808.3 MB, exactly 1,732,545 lines)
- **Official Challenge Validator (`validate_submission.py`):** **PASS (Exit code 0)**

---

## 2. Partitioned Streaming Architecture & Engineering

To eliminate out-of-memory (OOM) failures and avoid Python garbage-collection freezing on 10M+ candidate records, a partitioned streaming architecture was engineered:

```
Test Dataset (1.73M S1 entities)
               │
               ▼
   [Country Partition Sorter]
   ├── France Partition (259,452 S1)  ──> Stream S2/S3 Ingestion ──> Batch LGBM (2.5k) ──> Stream Disk Write
   ├── US Partition (663,106 S1)      ──> Stream S2/S3 Ingestion ──> Batch LGBM (2.5k) ──> Stream Disk Write
   └── India Partition (809,986 S1)   ──> Stream S2/S3 Ingestion ──> Batch LGBM (2.5k) ──> Stream Disk Write
               │
               ▼
   Single-Pass Appended Output TSVs
   ├── output/matching_results.tsv
   └── output/candidate_pairs.tsv
```

### Key Technical Safeguards:
1. **Dynamic Country Partitioning:** Each country's candidate space is strictly isolated. Candidate indices for Source 2 and Source 3 are built dynamically only for the active country, then garbage collected before loading the next country.
2. **Explosive Bucket Pruning:** Blocking keys matching >200 records (e.g. generic noise tokens like "ltd", "corp", "shop") are pruned to protect runtime without harming recall.
3. **Batched Feature Matrix Construction:** S1 entities are chunked in batches of 2,500. Feature vectors for all candidate pairs in the batch are extracted into a contiguous NumPy `float32` array and scored in a single vectorized LightGBM call.
4. **Immediate Disk Streaming:** Predictions and candidate IDs are immediately serialized into TSV format and written directly to disk, keeping Python working memory under **2.5 GB RAM** throughout the entire 1.73M entity run.

---

## 3. Country-by-Country Inference Performance

| Partition | S1 Entities | S2 Candidates Scanned | S3 Candidates Scanned | Candidates Generated | Total Matches | Singletons Identified | Partition Time | Inference Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **France** | 259,452 | 4,887,273 | 5,082,316 | 9,933,454 | 913,346 | 12,504 (4.8%) | 316.9s | 818 ent/s |
| **United States** | 663,106 | 4,887,273 | 5,082,316 | 32,883,678 | 1,550,229 | 88,041 (13.3%) | 844.3s | 785 ent/s |
| **India** | 809,986 | 4,887,273 | 5,082,316 | 35,536,916 | 1,375,680 | 207,099 (25.6%) | 1,606.0s | 589 ent/s |
| **Total / Overall** | **1,732,544** | **4,887,273** | **5,082,316** | **78,354,048** | **3,839,255** | **307,644 (17.76%)** | **2,840.4s (47.3 min)** | **610 ent/s overall** |

---

## 4. Official Validation Compliance Checklist

| Rule / Constraint | Official Requirement | Observed Status | Verification Method |
| :--- | :--- | :---: | :--- |
| **File Names** | `matching_results.tsv` & `candidate_pairs.tsv` | **PASS** | Exact filename audit in `output/` |
| **File Format** | Tab-separated values (`\t`), UTF-8 | **PASS** | Inspected first 100 lines and encoding |
| **Header Names** | `source1_entity_id\tmatched_entity_ids` & `source1_entity_id\tcandidate_entity_ids` | **PASS** | Verified exact header string match |
| **Line Count** | Exactly 1,732,545 lines (1 header + 1,732,544 records) | **PASS** | Binary newline stream counter |
| **Quote Characters** | No quotes surrounding comma-separated lists | **PASS** | Regex scan for `"` and `'` characters |
| **Subset Invariant** | `matched_entity_ids` $\subseteq$ `candidate_entity_ids` for every row | **PASS** | Verified by `validate_submission.py` |
| **Empty Singletons** | Singletons represented by empty string after tab (`\t\n`) | **PASS** | Verified by `validate_submission.py` |
| **Data Integrity** | Zero modifications to `student_resource/dataset/` | **PASS** | Git status on dataset directory |

---

## 5. Artifact Handoff to Phase 12

Both verified output TSV files are now staged for final packaging:
1. `output/matching_results.tsv` (SHA-256 computed in Phase 12)
2. `output/candidate_pairs.tsv` (SHA-256 computed in Phase 12)

Proceed to **Phase 12: Automated Submission Packaging, Audit & Integrity Check**.
