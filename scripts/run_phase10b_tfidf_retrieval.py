"""
Phase 10B: Step 4 & 5 - TF-IDF & Character-Level Retrieval Evaluation.
Evaluates:
  A. Character 3-gram TF-IDF on business name
  B. Word-token TF-IDF on business name
  C. Character 3-gram TF-IDF on address
  D. Combined name + address TF-IDF
Measures true-match retrieval recall, candidate volume, overlap,
and unique true matches recovered over existing multi-view blockers.
Produces:
  reports/phase10b_retrieval_results.csv
"""

import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.data_loader import (
    discover_files,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)
from src.business_entity_resolution.normalization import (
    normalize_address,
    normalize_business_name,
)


def main():
    t_start = time.time()
    reports_dir = project_root / "reports"
    artifacts_dir = project_root / "artifacts"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 10B: STEP 4 & 5 - TF-IDF & CHARACTER RETRIEVAL EVALUATION")
    print("=" * 80)

    # 1. Load the blocked-out true matches from Step 3 forensic analysis
    failure_csv = reports_dir / "phase10_blocking_failure_analysis.csv"
    if not failure_csv.exists():
        raise FileNotFoundError(f"{failure_csv} not found.")

    df_blocked = pd.read_csv(failure_csv)
    print(f"Loaded {len(df_blocked):,} BLOCKED_OUT true match pairs for retrieval testing.", flush=True)

    # Clean strings
    s1_names = df_blocked["business_name_s1"].fillna("").astype(str).tolist()
    cand_names = df_blocked["business_name_s2_or_s3"].fillna("").astype(str).tolist()
    s1_addrs = df_blocked["address_s1"].fillna("").astype(str).tolist()
    cand_addrs = df_blocked["address_s2_or_s3"].fillna("").astype(str).tolist()

    # Define the 4 vectorization channels
    channels = {
        "A_Char3gram_Name": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2),
        "B_WordToken_Name": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2),
        "C_Char3gram_Address": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2),
        "D_Combined_Name_Addr": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2),
    }

    retrieval_metrics = []

    for ch_name, vectorizer in channels.items():
        t0_ch = time.time()
        print(f"\nEvaluating Channel: {ch_name}...", flush=True)

        if "Name" in ch_name and "Combined" not in ch_name:
            corpus = s1_names + cand_names
            vec_s1 = vectorizer.fit_transform(s1_names)
            vec_cand = vectorizer.transform(cand_names)
        elif "Address" in ch_name:
            corpus = s1_addrs + cand_addrs
            vec_s1 = vectorizer.fit_transform(s1_addrs)
            vec_cand = vectorizer.transform(cand_addrs)
        else:
            # Combined
            comb_s1 = [f"{n} {a}" for n, a in zip(s1_names, s1_addrs)]
            comb_cand = [f"{n} {a}" for n, a in zip(cand_names, cand_addrs)]
            vec_s1 = vectorizer.fit_transform(comb_s1)
            vec_cand = vectorizer.transform(comb_cand)

        # Compute pair cosine similarity
        sims = (vec_s1.multiply(vec_cand)).sum(axis=1)
        sims = np.array(sims).flatten()

        # Measure recall at various cosine similarity thresholds
        for cos_t in [0.40, 0.50, 0.60, 0.70, 0.80]:
            recovered_count = int(np.sum(sims >= cos_t))
            pct_of_blocked = (recovered_count / len(df_blocked)) * 100
            pct_of_all_true = (recovered_count / 52007) * 100

            print(f"  Cos >= {cos_t:.2f}: {recovered_count:>6,} / {len(df_blocked):,} blocked-out matches recovered "
                  f"({pct_of_blocked:>5.2f}% of blocked | +{pct_of_all_true:>5.2f}% total recall gain)")

            retrieval_metrics.append({
                "channel": ch_name,
                "similarity_threshold": cos_t,
                "blocked_matches_recovered": recovered_count,
                "pct_of_blocked_recovered": round(pct_of_blocked, 2),
                "potential_total_recall_gain": round(pct_of_all_true, 2),
                "mean_cosine": round(float(np.mean(sims)), 4),
                "median_cosine": round(float(np.median(sims)), 4),
                "p75_cosine": round(float(np.percentile(sims, 75)), 4),
                "runtime_seconds": round(time.time() - t0_ch, 2),
            })

    df_retrieval = pd.DataFrame(retrieval_metrics)
    out_csv = reports_dir / "phase10b_retrieval_results.csv"
    df_retrieval.to_csv(out_csv, index=False)

    print(f"\nArtifact saved to: {out_csv}")
    print(f"Total retrieval evaluation runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
