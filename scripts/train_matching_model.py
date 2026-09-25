"""
Phase 7 Execution Script: Matching Classifier Model Training & Comparison.
Builds and caches training pairs (positives from ground truth, hard negatives from blocking),
trains and compares Logistic Regression vs LightGBM, evaluates validation performance,
saves the winning model to models/, and logs artifacts.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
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
from src.business_entity_resolution.classifier import MLPairMatcher, PairMatchingModel
from src.business_entity_resolution.features import FEATURE_NAMES, extract_pair_features
from src.business_entity_resolution.metrics import compute_macro_f_beta
from src.business_entity_resolution.normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)


def generate_training_pairs(
    discovery: dict,
    num_train_entities: int = 15000,
    force_rebuild: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct labeled pair dataset with local disk caching:
    - Positive pairs: True matches from ground truth
    - Hard negative pairs: Candidates retrieved by multi-key blocking that are non-matches
    """
    cache_dir = project_root / "artifacts" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_x = cache_dir / f"train_pairs_X_{num_train_entities}.npy"
    cache_y = cache_dir / f"train_pairs_y_{num_train_entities}.npy"

    if not force_rebuild and cache_x.exists() and cache_y.exists():
        print(f"\n[1/5] Loading cached training pairs from {cache_x.name}...", flush=True)
        X = np.load(cache_x)
        y = np.load(cache_y)
        if X.shape[1] == len(FEATURE_NAMES):
            print(f"      Loaded {len(X):,} labeled pairs ({np.sum(y == 1):,} pos, {np.sum(y == 0):,} neg, {X.shape[1]} features)", flush=True)
            return X, y
        print("      Cached feature dimension mismatch. Rebuilding...", flush=True)

    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "train_s1_ids.txt", "r", encoding="utf-8") as f:
        train_s1_ids = [line.strip() for line in f if line.strip()][:num_train_entities]
    train_s1_set = set(train_s1_ids)

    print(f"\n[1/5] Loading training records for {len(train_s1_set):,} entities...", flush=True)
    df_s1 = load_source_file(discovery["train_source1"]["path"])
    sample_s1 = df_s1[df_s1["entity_id"].isin(train_s1_set)].copy().reset_index(drop=True)
    del df_s1
    gc.collect()

    df_gt = load_ground_truth(discovery["train_ground_truth"]["path"])
    sample_gt = df_gt[df_gt["source1_entity_id"].isin(train_s1_set)].copy().reset_index(drop=True)
    del df_gt
    gc.collect()

    gt_map = {}
    for _, row in sample_gt.iterrows():
        s1_id = row["source1_entity_id"]
        m_str = str(row["matched_entity_ids"]).strip()
        gt_map[s1_id] = set(m_str.split(",")) if m_str else set()

    all_true_cand_ids = set()
    for s in gt_map.values():
        all_true_cand_ids.update(s)

    # Load candidate partners from S2 and S3
    print(f"\n[2/5] Indexing candidates and generating positive & hard negative pairs...", flush=True)
    cand_records = {}
    train_index = {}

    for src_key in ["train_source2", "train_source3"]:
        df_src = load_source_file(discovery[src_key]["path"])
        countries = df_src["country"].fillna("").astype(str).values
        names = df_src["business_name"].fillna("").astype(str).values
        addrs = df_src["business_address"].fillna("").astype(str).values
        ids = df_src["entity_id"].values
        n_rows = len(df_src)

        for i in range(n_rows):
            eid = ids[i]
            if eid in all_true_cand_ids:
                cand_records[eid] = {
                    "entity_id": eid,
                    "business_name": names[i],
                    "business_address": addrs[i],
                    "country": countries[i],
                }

            norm = normalize_business_name(names[i], strip_legal=True, sort_tokens=False)
            if norm:
                c = countries[i].strip()
                item = (eid, names[i], addrs[i], c)
                train_index.setdefault((c, norm), []).append(item)
                tokens = norm.split()
                if len(tokens) > 1:
                    train_index.setdefault((c, " ".join(sorted(tokens))), []).append(item)

        del df_src
        gc.collect()

    print(f"      Indexed candidates. True matches in pool: {len(cand_records):,}", flush=True)

    # Extract features for positive and hard negative pairs
    print(f"\n[3/5] Extracting {len(FEATURE_NAMES)}-dimensional feature vectors...", flush=True)
    t0_feat = time.time()
    feature_rows = []
    labels = []

    for _, s1_row in sample_s1.iterrows():
        s1_id = s1_row["entity_id"]
        s1_name_raw = str(s1_row["business_name"]) if pd.notna(s1_row["business_name"]) else ""
        s1_addr_raw = str(s1_row["business_address"]) if pd.notna(s1_row["business_address"]) else ""
        s1_country = str(s1_row["country"]) if pd.notna(s1_row["country"]) else ""

        s1_name_norm = normalize_business_name(s1_name_raw, strip_legal=True)
        s1_addr_norm = normalize_address(s1_addr_raw)
        s1_numbers = extract_address_numbers(s1_addr_raw)

        true_matches = gt_map.get(s1_id, set())

        # Positives
        for cand_id in true_matches:
            if cand_id in cand_records:
                c_rec = cand_records[cand_id]
                vec = extract_pair_features(
                    s1_name_raw=s1_name_raw,
                    s1_name_norm=s1_name_norm,
                    s1_addr_raw=s1_addr_raw,
                    s1_addr_norm=s1_addr_norm,
                    s1_country=s1_country,
                    s1_numbers=s1_numbers,
                    cand_id=cand_id,
                    cand_name_raw=c_rec["business_name"],
                    cand_name_norm=normalize_business_name(c_rec["business_name"], strip_legal=True),
                    cand_addr_raw=c_rec["business_address"],
                    cand_addr_norm=normalize_address(c_rec["business_address"]),
                    cand_country=c_rec["country"],
                    cand_numbers=extract_address_numbers(c_rec["business_address"])
                )
                feature_rows.append(vec)
                labels.append(1)

        # Hard Negatives (retrieved by blocking on S1 name, but NOT in true matches)
        retrieved_items = train_index.get((s1_country, s1_name_norm), [])
        hard_negs_added = 0
        for cand_id, c_name, c_addr, c_country in retrieved_items:
            if cand_id not in true_matches and hard_negs_added < 3:
                vec = extract_pair_features(
                    s1_name_raw=s1_name_raw,
                    s1_name_norm=s1_name_norm,
                    s1_addr_raw=s1_addr_raw,
                    s1_addr_norm=s1_addr_norm,
                    s1_country=s1_country,
                    s1_numbers=s1_numbers,
                    cand_id=cand_id,
                    cand_name_raw=c_name,
                    cand_name_norm=normalize_business_name(c_name, strip_legal=True),
                    cand_addr_raw=c_addr,
                    cand_addr_norm=normalize_address(c_addr),
                    cand_country=c_country,
                    cand_numbers=extract_address_numbers(c_addr)
                )
                feature_rows.append(vec)
                labels.append(0)
                hard_negs_added += 1

    del train_index
    gc.collect()

    X = np.array(feature_rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    # Save to cache
    np.save(cache_x, X)
    np.save(cache_y, y)
    print(f"      Dataset cached: {len(X):,} labeled pairs ({np.sum(y == 1):,} positives, {np.sum(y == 0):,} negatives) in {time.time() - t0_feat:.2f}s", flush=True)
    return X, y


def train_and_evaluate_models(val_sample_size: int = 10000):
    total_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    models_dir = project_root / "models"
    artifacts_models_dir = project_root / "artifacts" / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate Training Data
    X_train, y_train = generate_training_pairs(discovery, num_train_entities=15000, force_rebuild=True)

    # 2. Train and Compare Models
    print("\n[4/5] Training candidate matching classifiers...", flush=True)

    models_to_test = [
        ("LogisticRegression", PairMatchingModel(model_type="logistic_regression", C=1.0)),
        ("LightGBM", PairMatchingModel(model_type="lightgbm", n_estimators=100, learning_rate=0.08, max_depth=6)),
    ]

    trained_models = {}

    for name, model in models_to_test:
        t0_fit = time.time()
        print(f"      Fitting {name}...", flush=True)
        model.fit(X_train, y_train)
        fit_time = round(time.time() - t0_fit, 2)

        # Train accuracy & AUC
        train_probs = model.predict_proba(X_train)
        from sklearn.metrics import roc_auc_score, accuracy_score
        train_acc = round(accuracy_score(y_train, (train_probs >= 0.5).astype(int)), 4)
        train_auc = round(roc_auc_score(y_train, train_probs), 4)

        print(f"        {name} trained in {fit_time}s | Train Acc: {train_acc} | Train AUC: {train_auc}", flush=True)
        trained_models[name] = (model, fit_time, train_acc, train_auc)

    # 3. Validation Evaluation
    print(f"\n[5/5] Evaluating models on validation holdout ({val_sample_size:,} entities)...", flush=True)

    # Load validation split
    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    val_s1 = df_s1_all[df_s1_all["entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_s1_all

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_gt_all
    gc.collect()

    val_gt_map = dict(zip(val_gt["source1_entity_id"], val_gt["matched_entity_ids"]))

    # Sequentially index S2 and S3 for validation matcher
    val_matcher = MLPairMatcher(classifier=models_to_test[0][1], threshold=0.50)
    for src_key in ["train_source2", "train_source3"]:
        t0_s = time.time()
        df_src = load_source_file(discovery[src_key]["path"])
        val_matcher.fit_source(df_src)
        print(f"      Validation index: {src_key} ({len(df_src):,} rows) loaded in {time.time()-t0_s:.2f}s", flush=True)
        del df_src
        gc.collect()

    # Compare each model's validation Macro F_0.5
    comparison_records = []
    best_f_score = -1.0
    best_model_name = None

    for name, (model, fit_time, train_acc, train_auc) in trained_models.items():
        val_matcher.classifier = model
        t0_eval = time.time()
        preds, _ = val_matcher.predict(val_s1)
        eval_time = round(time.time() - t0_eval, 2)

        m = compute_macro_f_beta(val_gt_map, preds, beta=0.5)

        record = {
            "model_name": name,
            "train_fit_time_s": fit_time,
            "train_accuracy": train_acc,
            "train_auc": train_auc,
            "val_inference_time_s": eval_time,
            "val_macro_precision": round(m["macro_precision"], 5),
            "val_macro_recall": round(m["macro_recall"], 5),
            "val_macro_f_0.5": round(m["macro_f_0.5"], 5),
            "val_singleton_acc": round(m["singleton_accuracy"], 5),
            "val_multi_match_f_0.5": round(m["multi_match_f_beta"], 5),
        }
        comparison_records.append(record)

        if m["macro_f_0.5"] > best_f_score:
            best_f_score = m["macro_f_0.5"]
            best_model_name = name

    df_comp = pd.DataFrame(comparison_records)
    comp_csv = reports_dir / "model_comparison_phase7.csv"
    df_comp.to_csv(comp_csv, index=False)
    print(f"\nSaved model comparison report to: {comp_csv}", flush=True)

    # Save winning model
    winning_model, _, _, _ = trained_models[best_model_name]
    model_save_path = models_dir / f"matching_classifier_{best_model_name.lower()}.joblib"
    winning_model.save(str(model_save_path))
    print(f"Saved best model ({best_model_name}) to: {model_save_path}", flush=True)

    # Save scores artifact
    scores_artifact = artifacts_models_dir / "phase7_classifier_scores.json"
    with open(scores_artifact, "w", encoding="utf-8") as f:
        json.dump({
            "phase": "Phase 7 — Matching Classifier Model",
            "best_model": best_model_name,
            "model_path": str(model_save_path),
            "comparison": comparison_records,
            "feature_names": FEATURE_NAMES,
            "feature_importances": winning_model.get_feature_importances()
        }, f, indent=2)
    print(f"Saved Phase 7 scores artifact to: {scores_artifact}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("PHASE 7 MODEL COMPARISON SUMMARY")
    print("=" * 80, flush=True)
    print(f"{'Model':<20} | {'Macro F0.5':<11} | {'Precision':<10} | {'Recall':<10} | {'Singleton':<10} | {'Inference':<10}")
    print("-" * 80, flush=True)
    for _, r in df_comp.iterrows():
        print(f"{r['model_name']:<20} | {r['val_macro_f_0.5']:<11.5f} | {r['val_macro_precision']:<10.5f} | {r['val_macro_recall']:<10.5f} | {r['val_singleton_acc']:<10.5f} | {r['val_inference_time_s']:<10.2f}s", flush=True)
    print("=" * 80, flush=True)

    return df_comp


if __name__ == "__main__":
    train_and_evaluate_models(val_sample_size=10000)
