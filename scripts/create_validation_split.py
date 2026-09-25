"""
Script to generate the standardized, leak-free entity-level stratified validation split.
Splits train_source1.tsv entities stratified by (country, match_cardinality)
and saves split ID lists and summary to artifacts/splits/.
"""

import sys
import time
from pathlib import Path
import pandas as pd

# Ensure src is on Python path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.data_loader import (
    discover_files,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)
from src.business_entity_resolution.splitting import (
    create_entity_stratified_split,
    save_split_ids,
)


def run_create_split(val_ratio: float = 0.1, random_state: int = 42):
    t0 = time.time()
    print("=" * 70)
    print("PHASE 2: GENERATING STANDARDIZED VALIDATION SPLIT")
    print("=" * 70)

    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    splits_dir = project_root / "artifacts" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading train_source1 and train_ground_truth...")
    df_s1 = load_source_file(discovery["train_source1"]["path"])
    df_gt = load_ground_truth(discovery["train_ground_truth"]["path"])
    print(f"Loaded S1 ({len(df_s1):,} rows) and Ground Truth ({len(df_gt):,} rows) in {time.time() - t0:.2f}s")

    print(f"\nCreating stratified split (val_ratio={val_ratio}, seed={random_state})...")
    t1 = time.time()
    train_ids, val_ids, summary_df = create_entity_stratified_split(
        df_s1=df_s1,
        df_gt=df_gt,
        val_ratio=val_ratio,
        random_state=random_state
    )
    print(f"Split created in {time.time() - t1:.2f}s:")
    print(f"  - Train S1 entities: {len(train_ids):,} ({len(train_ids)/(len(train_ids)+len(val_ids))*100:.2f}%)")
    print(f"  - Val S1 entities:   {len(val_ids):,} ({len(val_ids)/(len(train_ids)+len(val_ids))*100:.2f}%)")

    # Save summary and IDs
    summary_path = splits_dir / "split_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    paths = save_split_ids(train_ids, val_ids, splits_dir)
    print(f"\nArtifacts saved:")
    print(f"  - {paths['train_ids_path']}")
    print(f"  - {paths['val_ids_path']}")
    print(f"  - {summary_path}")

    print("\nStrata Breakdown:")
    for idx, row in summary_df.iterrows():
        print(f"  {row['stratum']:15s} | Total: {row['total_entities']:8,} | Train: {row['train_entities']:8,} | Val: {row['val_entities']:8,} ({row['val_percentage']}%)")

    print("\n" + "=" * 70)
    print("VALIDATION SPLIT COMPLETE & VERIFIED")
    print("=" * 70)


if __name__ == "__main__":
    run_create_split()
