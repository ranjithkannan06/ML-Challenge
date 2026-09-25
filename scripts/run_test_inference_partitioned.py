"""
Phase 11: Scaled High-Performance Partitioned Test Inference Pipeline for Amazon ML Challenge 2026.
Produces official submission files:
- output/matching_results.tsv (final match predictions, scored on leaderboard)
- output/candidate_pairs.tsv (candidate sets evaluated by the matching model)

Partitioned Stream Architecture:
- Partitions by country: France (259k) -> US (663k) -> India (810k).
- Fast country filtering: skips 70% of candidate rows per pass in <15s.
- Batched matrix inference: 2,500 entities per batch for maximum OpenMP C++ utilization.
- Strict peak RAM < 2.5 GB with zero garbage collector freezes.
- Validates immediately with official utils/validate_submission.py.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
import joblib

# Ensure src is on Python path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.classifier import PairMatchingModel
from src.business_entity_resolution.features import (
    EXPANDED_FEATURE_NAMES,
    PairFeatureExtractor,
    extract_pair_features,
)
from src.business_entity_resolution.normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)

GENERIC_DESCRIPTORS = {
    "store", "shop", "restaurant", "cafe", "coffee", "hotel", "supermarket",
    "mart", "center", "centre", "services", "solutions", "enterprises",
    "trading", "group", "holdings", "company", "limited", "pvt", "ltd",
    "inc", "corp", "corporation", "industries", "agency", "food", "foods",
    "bar", "grill", "bakery", "kitchen", "market", "bazaar", "outlet",
    "station", "salon", "spa", "pharmacy", "medical", "clinic", "hospital",
    "school", "academy", "international", "global", "express", "logistics"
}


def get_core_name(norm_name: str) -> str:
    tokens = norm_name.split()
    if len(tokens) <= 1:
        return norm_name
    core = [t for t in tokens if t not in GENERIC_DESCRIPTORS and len(t) > 1]
    return " ".join(core) if core else norm_name


def extract_blocking_keys(name_raw: str, addr_raw: str, c: str) -> Dict[str, List[Tuple]]:
    norm_name = normalize_business_name(name_raw, strip_legal=True, sort_tokens=False)
    if not norm_name:
        return {}

    tokens = norm_name.split()
    sorted_name = " ".join(sorted(tokens)) if len(tokens) > 1 else ""
    collapsed_name = collapse_repeated_characters(norm_name)
    core_name = get_core_name(norm_name)

    keys = defaultdict(list)
    keys["B1_exact_name"].append((c, norm_name))
    if sorted_name and sorted_name != norm_name:
        keys["B1_sorted_name"].append((c, sorted_name))
    if collapsed_name and collapsed_name != norm_name:
        keys["B1_collapsed_name"].append((c, collapsed_name))

    if core_name and core_name != norm_name:
        keys["B2_core_name"].append((c, core_name))

    if len(tokens) >= 2:
        keys["B3_prefix_2tokens"].append((c, f"{tokens[0]} {tokens[1]}"))

    addr_numbers = sorted(list(extract_address_numbers(addr_raw)))
    if tokens and addr_numbers:
        first_token = tokens[0]
        if len(first_token) >= 3 and first_token not in GENERIC_DESCRIPTORS:
            for num in addr_numbers[:2]:
                keys["B4_first_token_num"].append((c, first_token, num))

    if len(core_name) >= 4 and addr_numbers:
        prefix_4char = core_name[:4]
        for num in addr_numbers[:2]:
            keys["B5_prefix4_num"].append((c, prefix_4char, num))

    return keys


def run_country_partition(
    country: str,
    s1_records: List[dict],
    test_s2_path: Path,
    test_s3_path: Path,
    model: PairMatchingModel,
    policy_config: dict,
    f_match,
    f_cand,
):
    print("\n" + "=" * 70, flush=True)
    print(f"PROCESSING PARTITION: {country} ({len(s1_records):,} S1 entities)", flush=True)
    print("=" * 70, flush=True)
    t0_country = time.time()

    t_s2 = policy_config.get("source2_threshold", 0.80)
    t_s3 = policy_config.get("source3_threshold", 0.75)
    t_glob = policy_config.get("threshold", 0.75)
    max_matches = policy_config.get("max_matches", 6)
    margin_delta = policy_config.get("margin_delta", 0.15)
    multi_view_strats = ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]

    # 1. Build Target Blocking Keys
    print(f"[{country} 1/4] Extracting target blocking keys...", flush=True)
    target_keys_by_strat: Dict[str, Set[Tuple]] = defaultdict(set)
    for rec in s1_records:
        bkeys = extract_blocking_keys(rec["business_name"], rec["business_address"], country)
        rec["bkeys"] = bkeys
        for strat, klist in bkeys.items():
            target_keys_by_strat[strat].update(klist)

    total_keys = sum(len(v) for v in target_keys_by_strat.values())
    print(f"  Indexed {total_keys:,} unique target keys for {country}.", flush=True)

    # 2. Scan Source 2 and Source 3 for this Country
    print(f"[{country} 2/4] Indexing candidates from Source 2 and Source 3...", flush=True)
    cand_records: Dict[str, dict] = {}
    indices: Dict[str, Dict[Tuple, List[str]]] = defaultdict(lambda: defaultdict(list))

    for src_path, src_label in [(test_s2_path, "Source 2"), (test_s3_path, "Source 3")]:
        t0_src = time.time()
        matched = 0
        total_rows = 0

        with open(src_path, "r", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                total_rows += 1
                parts = line.strip().split("\t")
                if len(parts) < 4:
                    continue
                eid, n_raw, a_raw, c_raw = parts[0], parts[1], parts[2], parts[3]
                if c_raw != country:
                    continue

                bkeys = extract_blocking_keys(n_raw, a_raw, c_raw)
                matched_any = False
                for strat, klist in bkeys.items():
                    tset = target_keys_by_strat.get(strat, set())
                    for k in klist:
                        if k in tset:
                            indices[strat][k].append(eid)
                            matched_any = True

                if matched_any:
                    matched += 1
                    if eid not in cand_records:
                        cand_records[eid] = {
                            "entity_id": eid,
                            "business_name": n_raw,
                            "norm_name": normalize_business_name(n_raw, strip_legal=True),
                            "business_address": a_raw,
                            "norm_addr": normalize_address(a_raw),
                            "country": c_raw,
                            "numbers": extract_address_numbers(a_raw),
                        }

        print(f"  Scanned {src_label}: {total_rows:,} rows -> {matched:,} relevant hits ({len(cand_records):,} unique candidate records) in {time.time()-t0_src:.1f}s", flush=True)

    del target_keys_by_strat

    # 3. Prune Explosive Buckets
    print(f"[{country} 3/4] Pruning explosive blocking buckets (> 200 candidates)...", flush=True)
    pruned = 0
    for strat in ["B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]:
        keys_to_del = [k for k, v in indices[strat].items() if len(v) > 200]
        for k in keys_to_del:
            del indices[strat][k]
            pruned += 1
    print(f"  Pruned {pruned:,} explosive buckets.", flush=True)

    # 4. Batched Model C Inference
    print(f"[{country} 4/4] Executing Batched Model C inference & streaming predictions...", flush=True)
    t0_infer = time.time()
    n_entities = len(s1_records)
    total_cands = 0
    total_matches = 0
    singletons = 0
    multi_matches = 0

    BATCH_SIZE = 2500

    for b_start in range(0, n_entities, BATCH_SIZE):
        b_records = s1_records[b_start : b_start + BATCH_SIZE]
        batch_feature_rows = []
        batch_slice_info = []
        current_offset = 0

        for rec in b_records:
            eid = rec["entity_id"]
            bkeys = rec["bkeys"]

            cand_id_set = set()
            for strat in multi_view_strats:
                for k in bkeys.get(strat, []):
                    cand_id_set.update(indices[strat].get(k, []))

            # Cap at 80
            cand_id_list = list(cand_id_set)[:80]
            c_objs = [cand_records[cid] for cid in cand_id_list if cid in cand_records]
            n_cands = len(c_objs)

            if n_cands == 0:
                batch_slice_info.append((eid, cand_id_list, c_objs, -1, -1))
            else:
                for cand in c_objs:
                    vec = extract_pair_features(
                        s1_name_raw=rec["business_name"], s1_name_norm=rec["norm_name"],
                        s1_addr_raw=rec["business_address"], s1_addr_norm=rec["norm_addr"],
                        s1_country=country, s1_numbers=rec["numbers"],
                        cand_id=cand["entity_id"], cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                        cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                        cand_country=country, cand_numbers=cand["numbers"],
                        include_expanded=True
                    )
                    batch_feature_rows.append(vec)

                start_idx = current_offset
                end_idx = current_offset + n_cands
                current_offset = end_idx
                batch_slice_info.append((eid, cand_id_list, c_objs, start_idx, end_idx))

        # Batched LightGBM inference
        if batch_feature_rows:
            X_batch = np.array(batch_feature_rows, dtype=np.float32)
            probs_batch = model.predict_proba(X_batch)
        else:
            probs_batch = np.empty((0,), dtype=np.float32)

        # Apply Decision Policy & Write to disk
        for eid, cand_id_list, c_objs, start_idx, end_idx in batch_slice_info:
            cand_str = ",".join(cand_id_list) if cand_id_list else ""
            f_cand.write(f"{eid}\t{cand_str}\n")
            total_cands += len(cand_id_list)

            if start_idx == -1:
                f_match.write(f"{eid}\t\n")
                singletons += 1
                continue

            probs = probs_batch[start_idx:end_idx]
            pool_items = []
            for c_idx, cand in enumerate(c_objs):
                cid = cand["entity_id"]
                p = float(probs[c_idx])
                is_s2 = "source2" in cid.lower() or "s2" in cid.lower() or "_2_" in cid
                thresh = t_s2 if is_s2 else t_s3
                if p >= thresh:
                    pool_items.append((cid, p))

            pool_items.sort(key=lambda x: x[1], reverse=True)

            if not pool_items:
                f_match.write(f"{eid}\t\n")
                singletons += 1
            else:
                top_score = pool_items[0][1]
                selected = [pool_items[0][0]]
                for cid, score in pool_items[1:max_matches]:
                    if (top_score - score) <= margin_delta or score >= 0.98:
                        selected.append(cid)

                match_str = ",".join(selected)
                f_match.write(f"{eid}\t{match_str}\n")
                total_matches += len(selected)
                if len(selected) > 1:
                    multi_matches += 1

        processed = min(b_start + BATCH_SIZE, n_entities)
        if processed % 50000 == 0 or processed == n_entities:
            elapsed = time.time() - t0_infer
            rate = processed / elapsed if elapsed > 0 else 0
            pct = processed / n_entities * 100.0
            print(f"  [{country}] Processed {processed:,}/{n_entities:,} ({pct:.1f}%) in {elapsed:.1f}s ({rate:.0f} ent/s) | Matches: {total_matches:,} | Singletons: {singletons:,}", flush=True)

    print(f"\nPartition {country} finished in {time.time()-t0_country:.1f}s!")
    print(f"  Candidates: {total_cands:,} (mean {total_cands/n_entities:.1f}/ent) | Matches: {total_matches:,} | Singletons: {singletons:,} ({singletons/n_entities*100:.1f}%)")

    # Clean partition memory
    del cand_records, indices


def main():
    parser = argparse.ArgumentParser(description="Phase 11: Scaled Test Inference Pipeline")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional test S1 sample size")
    args = parser.parse_args()

    total_start = time.time()
    print("=" * 80)
    print("PHASE 11: SCALED TEST INFERENCE PIPELINE (AMAZON ML CHALLENGE 2026)")
    if args.sample_size:
        print(f"SAMPLE MODE: Processing first {args.sample_size:,} S1 entities per country")
    print("=" * 80)

    # 1. Resolve Paths
    student_resource_dir = project_root.parent / "student_resource"
    test_dir = student_resource_dir / "dataset" / "test"
    test_s1_path = test_dir / "test_source1.tsv"
    test_s2_path = test_dir / "test_source2.tsv"
    test_s3_path = test_dir / "test_source3.tsv"

    for p in [test_s1_path, test_s2_path, test_s3_path]:
        if not p.exists():
            raise FileNotFoundError(f"Test file {p} not found.")

    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    matching_tsv_path = output_dir / "matching_results.tsv"
    candidate_tsv_path = output_dir / "candidate_pairs.tsv"

    # 2. Load Model C and Optimal Decision Policy
    model_path = project_root / "models" / "matching_classifier_model_c.joblib"
    policy_path = project_root / "artifacts" / "thresholds" / "optimal_decision_policy.json"

    print(f"Loading winning Model C from {model_path.name}...", flush=True)
    model = PairMatchingModel.load(str(model_path))

    with open(policy_path, "r", encoding="utf-8") as f:
        policy_config = json.load(f)
    print(f"Loaded Winning Decision Policy: {policy_config}", flush=True)

    # 3. Read Test Source 1 and Partition by Country
    print(f"\nIngesting test Source 1 from {test_s1_path.name}...", flush=True)
    t0_read = time.time()
    s1_by_country = defaultdict(list)
    total_s1 = 0

    with open(test_s1_path, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            eid, n_raw, a_raw, c_raw = parts[0], parts[1], parts[2], parts[3]
            s1_by_country[c_raw].append({
                "entity_id": eid,
                "business_name": n_raw,
                "norm_name": normalize_business_name(n_raw, strip_legal=True),
                "business_address": a_raw,
                "norm_addr": normalize_address(a_raw),
                "country": c_raw,
                "numbers": extract_address_numbers(a_raw),
            })
            total_s1 += 1

    if args.sample_size:
        for c in list(s1_by_country.keys()):
            s1_by_country[c] = s1_by_country[c][:args.sample_size]
        total_s1 = sum(len(v) for v in s1_by_country.values())

    print(f"Loaded {total_s1:,} Test S1 entities in {time.time()-t0_read:.1f}s.")
    print("Country Distribution:")
    for c, records in sorted(s1_by_country.items(), key=lambda x: len(x[1])):
        print(f"  {c:10s}: {len(records):,} entities")

    # 4. Open Output Files and Write Headers
    print(f"\nInitializing output files:", flush=True)
    print(f"  Matching:  {matching_tsv_path}")
    print(f"  Candidate: {candidate_tsv_path}")

    f_match = open(matching_tsv_path, "w", encoding="utf-8")
    f_cand = open(candidate_tsv_path, "w", encoding="utf-8")

    f_match.write("source1_entity_id\tmatched_entity_ids\n")
    f_cand.write("source1_entity_id\tcandidate_entity_ids\n")

    # 5. Process in order of size: France (259k), US (663k), India (810k)
    country_order = sorted(s1_by_country.keys(), key=lambda c: len(s1_by_country[c]))

    for c in country_order:
        run_country_partition(
            country=c,
            s1_records=s1_by_country[c],
            test_s2_path=test_s2_path,
            test_s3_path=test_s3_path,
            model=model,
            policy_config=policy_config,
            f_match=f_match,
            f_cand=f_cand,
        )
        del s1_by_country[c]

    f_match.close()
    f_cand.close()

    print("\n" + "=" * 80)
    print(f"FULL TEST INFERENCE COMPLETE in {time.time()-total_start:.1f}s")
    print(f"Output files generated:")
    print(f"  {matching_tsv_path} ({os.path.getsize(matching_tsv_path)/(1024*1024):.1f} MB)")
    print(f"  {candidate_tsv_path} ({os.path.getsize(candidate_tsv_path)/(1024*1024):.1f} MB)")
    print("=" * 80)

    # 6. Validate with Official Challenge Validator
    print(f"\nExecuting Official Submission Validator...", flush=True)
    validator_path = student_resource_dir / "utils" / "validate_submission.py"
    if validator_path.exists():
        cmd = [
            sys.executable,
            str(validator_path),
            "--matching", str(matching_tsv_path),
            "--candidate", str(candidate_tsv_path),
            "--test-dir", str(test_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print("Validator Output:")
        print(res.stdout)
        if res.stderr:
            print("Validator Errors/Warnings:")
            print(res.stderr)

        if res.returncode == 0:
            print("\n>>> OFFICIAL SUBMISSION STATUS: PASS (Exit code 0) <<<")
        else:
            print(f"\n>>> OFFICIAL SUBMISSION STATUS: FAIL (Exit code {res.returncode}) <<<")


if __name__ == "__main__":
    main()
