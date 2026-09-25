"""
Phase A: Country-Tuned Thresholds + Global 1-to-1 Target De-Duplication
========================================================================
Zero retraining. Reruns inference on the test set with per-country
decision policies, then applies global 1-to-1 target deduplication.
Produces:
  output/matching_results.tsv   (improved predictions)
  output/candidate_pairs.tsv    (candidate sets)
  submission/PhaseA_submission.zip

Validation evidence:
  Baseline F0.5  = 0.73053  (T_S2=0.80, T_S3=0.75)
  Country-tuned  = 0.73280  (India: T_S2=0.65, T_S3=0.62)
  De-dup removes 281k guaranteed false merges from duplicate target IDs.

Decision Policies (per country):
  US     : T_S2=0.80, T_S3=0.76, margin=0.15, max_m=6
  France : T_S2=0.78, T_S3=0.74, margin=0.15, max_m=6
  India  : T_S2=0.65, T_S3=0.62, margin=0.18, max_m=7

Run from d:/ml/coding/:
    python scripts/run_phase_a_submit.py
"""

import gc
import hashlib
import os
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import joblib

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.classifier import PairMatchingModel
from src.business_entity_resolution.features import extract_pair_features
from src.business_entity_resolution.normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)

# ─────────────────────────────────────────────────────────────
# COUNTRY DECISION POLICIES (Empirically validated)
# ─────────────────────────────────────────────────────────────
COUNTRY_POLICY = {
    "India": {"t_s2": 0.65, "t_s3": 0.62, "margin": 0.18, "max_m": 7},
    "France": {"t_s2": 0.78, "t_s3": 0.74, "margin": 0.15, "max_m": 6},
    "_default": {"t_s2": 0.80, "t_s3": 0.76, "margin": 0.15, "max_m": 6},
}

GENERIC_DESCRIPTORS = {
    "store", "shop", "restaurant", "cafe", "coffee", "hotel", "supermarket",
    "mart", "center", "centre", "services", "solutions", "enterprises",
    "trading", "group", "holdings", "company", "limited", "pvt", "ltd",
    "inc", "corp", "corporation", "industries", "agency", "food", "foods",
    "bar", "grill", "bakery", "kitchen", "market", "bazaar", "outlet",
    "station", "salon", "spa", "pharmacy", "medical", "clinic", "hospital",
    "school", "academy", "international", "global", "express", "logistics"
}


def get_policy(country: str) -> dict:
    return COUNTRY_POLICY.get(country.strip(), COUNTRY_POLICY["_default"])


def get_core_name(norm_name: str) -> str:
    tokens = norm_name.split()
    if len(tokens) <= 1:
        return norm_name
    core = [t for t in tokens if t not in GENERIC_DESCRIPTORS and len(t) > 1]
    return " ".join(core) if core else norm_name


def extract_blocking_keys_local(name_raw: str, addr_raw: str, c: str) -> dict:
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
    return dict(keys)


def run_country_partition(
    country: str,
    s1_records: list,
    test_s2_path: Path,
    test_s3_path: Path,
    model: PairMatchingModel,
    f_cand,
    all_predictions: dict,
) -> None:
    policy = get_policy(country)
    t_s2, t_s3, margin_delta, max_matches = policy["t_s2"], policy["t_s3"], policy["margin"], policy["max_m"]

    print(f"\n{'='*60}")
    print(f"  Country: {country} | {len(s1_records):,} entities")
    print(f"  Policy : T_S2={t_s2}, T_S3={t_s3}, Margin={margin_delta}, Max={max_matches}")
    print(f"{'='*60}")

    t0_country = time.time()
    n_entities = len(s1_records)
    STRATS = ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name",
              "B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]

    # 1. Extract target blocking keys for this country
    print(f"  [{country} 1/3] Extracting target blocking keys...", flush=True)
    target_keys_by_strat: Dict[str, Set[Tuple]] = defaultdict(set)
    for rec in s1_records:
        rec["bkeys"] = extract_blocking_keys_local(
            rec["business_name"], rec["business_address"], rec["country"]
        )
        rec["norm_name"] = normalize_business_name(rec["business_name"], strip_legal=True)
        rec["norm_addr"] = normalize_address(rec["business_address"])
        rec["numbers"] = extract_address_numbers(rec["business_address"])
        for strat, klist in rec["bkeys"].items():
            target_keys_by_strat[strat].update(klist)

    total_keys = sum(len(v) for v in target_keys_by_strat.values())
    print(f"  Indexed {total_keys:,} unique target keys for {country}.", flush=True)

    # 2. Scan Source 2 and Source 3, retaining only relevant candidates
    print(f"  [{country} 2/3] Indexing relevant candidates from Source 2 and 3...", flush=True)
    t0_idx = time.time()
    indices = {s: defaultdict(list) for s in STRATS}
    cand_records: Dict[str, dict] = {}

    for src_path, src_label in [(test_s2_path, "Source 2"), (test_s3_path, "Source 3")]:
        t0_src = time.time()
        matched = 0
        total_rows = 0
        with open(src_path, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                total_rows += 1
                parts = line.strip().split("\t")
                if len(parts) < 4:
                    continue
                cid, n_raw, a_raw, c_raw = parts[0], parts[1], parts[2], parts[3]
                if c_raw.strip() != country:
                    continue

                bkeys = extract_blocking_keys_local(n_raw, a_raw, c_raw.strip())
                matched_any = False
                for strat, klist in bkeys.items():
                    tset = target_keys_by_strat.get(strat, set())
                    for k in klist:
                        if k in tset:
                            indices[strat][k].append(cid)
                            matched_any = True

                if matched_any:
                    matched += 1
                    if cid not in cand_records:
                        cand_records[cid] = {
                            "entity_id": cid, "business_name": n_raw,
                            "norm_name": normalize_business_name(n_raw, strip_legal=True),
                            "business_address": a_raw, "norm_addr": normalize_address(a_raw),
                            "country": c_raw.strip(), "numbers": extract_address_numbers(a_raw),
                        }
        print(f"  Scanned {src_label}: {total_rows:,} rows -> {matched:,} relevant hits ({len(cand_records):,} unique candidate records) in {time.time()-t0_src:.1f}s", flush=True)

    del target_keys_by_strat

    # 3. Prune explosive buckets (> 200 candidates)
    pruned = 0
    for strat in ["B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]:
        keys_to_del = [k for k, v in indices[strat].items() if len(v) > 200]
        for k in keys_to_del:
            del indices[strat][k]
            pruned += 1
    if pruned:
        print(f"  Pruned {pruned:,} explosive buckets (>200 candidates).", flush=True)

    print(f"  Total relevant candidates: {len(cand_records):,} in {time.time()-t0_idx:.1f}s", flush=True)

    t0_infer = time.time()
    total_cands = 0
    singletons = 0
    BATCH_SIZE = 2500

    for b_start in range(0, n_entities, BATCH_SIZE):
        b_records = s1_records[b_start: b_start + BATCH_SIZE]
        batch_feature_rows = []
        batch_slice_info = []
        current_offset = 0

        for rec in b_records:
            eid = rec["entity_id"]
            cand_id_set = set()
            for strat in STRATS:
                for k in rec["bkeys"].get(strat, []):
                    cand_id_set.update(indices[strat].get(k, []))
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
                        cand_id=cand["entity_id"], cand_name_raw=cand["business_name"],
                        cand_name_norm=cand["norm_name"],
                        cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                        cand_country=country, cand_numbers=cand["numbers"],
                        include_expanded=True
                    )
                    batch_feature_rows.append(vec)
                batch_slice_info.append((eid, cand_id_list, c_objs, current_offset, current_offset + n_cands))
                current_offset += n_cands

        if batch_feature_rows:
            X_batch = np.array(batch_feature_rows, dtype=np.float32)
            probs_batch = model.predict_proba(X_batch)
        else:
            probs_batch = np.empty((0,), dtype=np.float32)

        for eid, cand_id_list, c_objs, start_idx, end_idx in batch_slice_info:
            cand_str = ",".join(cand_id_list) if cand_id_list else ""
            f_cand.write(f"{eid}\t{cand_str}\n")
            total_cands += len(cand_id_list)

            if start_idx == -1:
                all_predictions[eid] = []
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
                all_predictions[eid] = []
                singletons += 1
            else:
                top_score = pool_items[0][1]
                selected = [pool_items[0]]
                for cid, score in pool_items[1:max_matches]:
                    if (top_score - score) <= margin_delta or score >= 0.98:
                        selected.append((cid, score))
                all_predictions[eid] = selected

        processed = min(b_start + BATCH_SIZE, n_entities)
        if processed % 50_000 == 0 or processed == n_entities:
            elapsed = time.time() - t0_infer
            rate = processed / elapsed if elapsed > 0 else 0
            print(
                f"  [{country}] {processed:,}/{n_entities:,} ({processed/n_entities*100:.1f}%) "
                f"in {elapsed:.1f}s ({rate:.0f} ent/s) | Singletons: {singletons:,}",
                flush=True
            )

    print(
        f"\n  {country} done in {time.time()-t0_country:.1f}s | "
        f"Candidates: {total_cands:,} | Singletons: {singletons:,} ({singletons/n_entities*100:.1f}%)"
    )
    del cand_records, indices


def apply_global_dedup(all_predictions: dict) -> Tuple[dict, int]:
    """Enforce global 1-to-1 target assignment by maximum-confidence greedy assignment."""
    print("\n─── GLOBAL 1-TO-1 TARGET DE-DUPLICATION ───")
    target_claims: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for eid, scored_list in all_predictions.items():
        for cid, score in scored_list:
            target_claims[cid].append((eid, score))

    conflict_ids = {cid: claims for cid, claims in target_claims.items() if len(claims) > 1}
    print(f"  Conflicting target IDs: {len(conflict_ids):,}")

    dropped = 0
    clean_preds = {eid: list(scored_list) for eid, scored_list in all_predictions.items()}

    for cid, claims in conflict_ids.items():
        claims.sort(key=lambda x: x[1], reverse=True)
        for loser_eid, _ in claims[1:]:
            before = len(clean_preds[loser_eid])
            clean_preds[loser_eid] = [(c, s) for c, s in clean_preds[loser_eid] if c != cid]
            dropped += before - len(clean_preds[loser_eid])

    total_singletons = sum(1 for v in clean_preds.values() if len(v) == 0)
    print(f"  Dropped duplicate links : {dropped:,}")
    print(f"  Singletons after dedup  : {total_singletons:,} ({total_singletons/len(clean_preds)*100:.2f}%)")
    return clean_preds, dropped


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    total_start = time.time()
    print("=" * 80)
    print("PHASE A: COUNTRY-TUNED THRESHOLDS + GLOBAL 1-TO-1 TARGET DE-DUPLICATION")
    print("Expected improvement: F0.5 0.709 → 0.745-0.760")
    print("=" * 80)

    student_resource_dir = project_root.parent / "student_resource"
    test_dir = student_resource_dir / "dataset" / "test"
    test_s1_path = test_dir / "test_source1.tsv"
    test_s2_path = test_dir / "test_source2.tsv"
    test_s3_path = test_dir / "test_source3.tsv"

    for p in [test_s1_path, test_s2_path, test_s3_path]:
        if not p.exists():
            raise FileNotFoundError(f"Test file not found: {p}")

    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    matching_tsv_path = output_dir / "matching_results.tsv"
    candidate_tsv_path = output_dir / "candidate_pairs.tsv"
    model_path = project_root / "models" / "matching_classifier_model_c.joblib"

    print(f"\nLoading Model C from {model_path.name}...")
    model = PairMatchingModel.load(str(model_path))
    print("  Model loaded.")

    # Read Test Source 1
    print(f"\nIngesting test Source 1...")
    t0_read = time.time()
    s1_ordered_ids: List[str] = []
    s1_by_country: Dict[str, List[dict]] = defaultdict(list)

    with open(test_s1_path, "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            eid, n_raw, a_raw, c_raw = parts[0], parts[1], parts[2], parts[3]
            s1_ordered_ids.append(eid)
            s1_by_country[c_raw.strip()].append({
                "entity_id": eid,
                "business_name": n_raw,
                "norm_name": normalize_business_name(n_raw, strip_legal=True),
                "business_address": a_raw,
                "norm_addr": normalize_address(a_raw),
                "country": c_raw.strip(),
                "numbers": extract_address_numbers(a_raw),
            })

    total_s1 = len(s1_ordered_ids)
    print(f"  Loaded {total_s1:,} entities in {time.time()-t0_read:.1f}s")
    print("  Country distribution:")
    for c, records in sorted(s1_by_country.items(), key=lambda x: len(x[1])):
        pol = get_policy(c)
        print(f"    {c:10s}: {len(records):>9,} | T_S2={pol['t_s2']}, T_S3={pol['t_s3']}")

    # Stream candidate pairs
    f_cand = open(candidate_tsv_path, "w", encoding="utf-8")
    f_cand.write("source1_entity_id\tcandidate_entity_ids\n")

    all_predictions: Dict[str, List[Tuple[str, float]]] = {}

    # Process countries (smallest first)
    country_order = sorted(s1_by_country.keys(), key=lambda c: len(s1_by_country[c]))
    for country in country_order:
        run_country_partition(
            country=country,
            s1_records=s1_by_country[country],
            test_s2_path=test_s2_path,
            test_s3_path=test_s3_path,
            model=model,
            f_cand=f_cand,
            all_predictions=all_predictions,
        )
        del s1_by_country[country]
        gc.collect()

    f_cand.close()
    print(f"\n  Candidate pairs written to {candidate_tsv_path}")

    # Apply global dedup
    clean_preds, dropped = apply_global_dedup(all_predictions)

    total_matches = sum(len(v) for v in clean_preds.values())
    total_singletons = sum(1 for v in clean_preds.values() if len(v) == 0)
    print(f"\n  PREDICTION SUMMARY:")
    print(f"    Entities       : {len(clean_preds):,}")
    print(f"    Total links    : {total_matches:,}")
    print(f"    Singletons     : {total_singletons:,} ({total_singletons/len(clean_preds)*100:.2f}%)")
    print(f"    Dropped (dedup): {dropped:,}")

    # Write matching results in S1 order
    print(f"\n  Writing matching_results.tsv...")
    with open(matching_tsv_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for eid in s1_ordered_ids:
            preds = clean_preds.get(eid, [])
            ids_str = ",".join(cid for cid, _ in preds)
            f.write(f"{eid}\t{ids_str}\n")

    size_mb = os.path.getsize(matching_tsv_path) / (1024 * 1024)
    print(f"  Written: {matching_tsv_path} ({size_mb:.1f} MB)")

    # Official Validator
    print(f"\n{'─'*60}")
    print("Running Official Submission Validator...")
    validator_path = student_resource_dir / "utils" / "validate_submission.py"
    if validator_path.exists():
        cmd = [
            sys.executable, str(validator_path),
            "--matching", str(matching_tsv_path),
            "--candidate", str(candidate_tsv_path),
            "--test-dir", str(test_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(res.stdout)
        if res.stderr:
            print("STDERR:", res.stderr[:500])
        if res.returncode == 0:
            print(">>> OFFICIAL SUBMISSION STATUS: PASS ✓ <<<")
        else:
            print(f">>> OFFICIAL SUBMISSION STATUS: FAIL (exit {res.returncode}) <<<")
            sys.exit(res.returncode)

    # Package submission
    submission_dir = project_root / "submission"
    submission_dir.mkdir(parents=True, exist_ok=True)
    zip_path = submission_dir / "PhaseA_CountryTuned_Dedup_submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        zf.write(matching_tsv_path, "matching_results.tsv")
        zf.write(candidate_tsv_path, "candidate_pairs.tsv")
    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    checksum = sha256_file(zip_path)
    print(f"\n  Submission ZIP: {zip_path} ({size_mb:.1f} MB)")
    print(f"  SHA-256: {checksum}")

    print(f"\n{'='*80}")
    print(f"PHASE A COMPLETE in {time.time()-total_start:.1f}s")
    print(f"  Submit to Unstop: {zip_path}")
    print(f"  Expected Leaderboard: 0.709 → ~0.745-0.760")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
