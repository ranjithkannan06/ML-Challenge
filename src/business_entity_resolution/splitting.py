"""
Validation Splitting Module for Business Entity Resolution.
Implements leak-free, stratified entity-level splitting based on country and match cardinality.
"""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd


def bucket_match_count(count: int) -> str:
    """Bucket match count into balanced categories for stratification."""
    if count == 0:
        return "0"
    elif count == 1:
        return "1"
    elif count == 2:
        return "2"
    elif count in (3, 4):
        return "3-4"
    else:
        return "5+"


def create_entity_stratified_split(
    df_s1: pd.DataFrame,
    df_gt: pd.DataFrame,
    val_ratio: float = 0.1,
    random_state: int = 42,
    stratify_cols: Optional[List[str]] = None
) -> Tuple[Set[str], Set[str], pd.DataFrame]:
    """
    Create leak-free train/validation entity ID sets.
    
    Stratification ensures both splits have identical distributions of:
    - Country (e.g. US vs India)
    - Match cardinality (singletons, 1-to-1, 1-to-many)
    
    Parameters:
    -----------
    df_s1: DataFrame with Source 1 records containing 'entity_id' and 'country'.
    df_gt: DataFrame with Ground Truth containing 'source1_entity_id' and 'matched_entity_ids'.
    val_ratio: Proportion of S1 entities allocated to validation (default 0.1 = 10%).
    random_state: Seed for reproducible deterministic splitting.
    stratify_cols: Custom stratification columns if desired.
    
    Returns:
    --------
    train_ids: Set of source1_entity_ids for training
    val_ids: Set of source1_entity_ids for validation
    split_summary: DataFrame summarizing counts and proportions across strata
    """
    # 1. Parse ground truth match counts
    gt_clean = df_gt[["source1_entity_id", "matched_entity_ids"]].copy()
    gt_clean["matched_entity_ids"] = gt_clean["matched_entity_ids"].fillna("").astype(str).str.strip()
    
    # Calculate match count per S1 entity
    gt_clean["match_count"] = gt_clean["matched_entity_ids"].apply(
        lambda s: len([x for x in s.split(",") if x.strip()]) if s else 0
    )
    gt_clean["match_bucket"] = gt_clean["match_count"].apply(bucket_match_count)

    # 2. Merge with S1 country information
    s1_info = df_s1[["entity_id", "country"]].copy()
    s1_info["country"] = s1_info["country"].fillna("UNKNOWN").astype(str)
    
    merged = pd.merge(
        s1_info,
        gt_clean[["source1_entity_id", "match_count", "match_bucket"]],
        left_on="entity_id",
        right_on="source1_entity_id",
        how="inner"
    )

    # 3. Create stratum key: country + match_bucket
    merged["stratum"] = merged["country"] + "_" + merged["match_bucket"]

    # 4. Stratified random sampling
    rng = np.random.RandomState(random_state)
    val_indices = []
    
    strata_counts = []
    for stratum, group in merged.groupby("stratum"):
        n_group = len(group)
        n_val = int(np.round(n_group * val_ratio))
        
        # Ensure at least 1 sample if ratio > 0 and group size >= 2
        if n_val == 0 and n_group >= 2 and val_ratio > 0:
            n_val = 1
        
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        
        val_idx = indices[:n_val]
        val_indices.extend(val_idx)

        strata_counts.append({
            "stratum": stratum,
            "total_entities": n_group,
            "val_entities": n_val,
            "train_entities": n_group - n_val,
            "val_percentage": round((n_val / n_group * 100), 2) if n_group > 0 else 0.0
        })

    val_mask = merged.index.isin(val_indices)
    val_df = merged[val_mask]
    train_df = merged[~val_mask]

    val_ids = set(val_df["entity_id"])
    train_ids = set(train_df["entity_id"])

    summary_df = pd.DataFrame(strata_counts)
    return train_ids, val_ids, summary_df


def save_split_ids(
    train_ids: Set[str],
    val_ids: Set[str],
    output_dir: Union[str, Path]
) -> Dict[str, Path]:
    """Save train and validation S1 ID sets to text files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_file = out_path / "train_s1_ids.txt"
    val_file = out_path / "val_s1_ids.txt"

    with open(train_file, "w", encoding="utf-8") as f:
        for s_id in sorted(train_ids):
            f.write(f"{s_id}\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for s_id in sorted(val_ids):
            f.write(f"{s_id}\n")

    return {"train_ids_path": train_file, "val_ids_path": val_file}
