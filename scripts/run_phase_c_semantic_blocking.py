"""
Phase C: Scoped Country-Partitioned MiniLM + FAISS Semantic Blocking
=====================================================================
This is the highest-impact improvement: raising blocking RECALL from ~66% to 85%+.

Architecture:
1. Identify all S1 test entities with 0 or <=2 blocking candidates ("residuals").
2. Embed residual S1 entity names with all-MiniLM-L6-v2 (fp16, batch=512, GPU).
3. For each country partition, embed S2+S3 names and build FAISS IndexIVFFlat.
4. Query top-k=30 nearest neighbors for each residual S1 entity by cosine sim.
5. Union semantic candidates with existing lexical candidates.
6. Rescore all expanded candidates with the Phase B ensemble.
7. Apply country-tuned thresholds + global 1-to-1 dedup.
8. Package final submission zip.

Key Insight: Country-partitioned FAISS means:
  - France S2/S3: ~1.2M vectors (index fits in 300 MB RAM)
  - India  S2/S3: ~4.5M vectors (index fits in 1.1 GB RAM)
  - US     S2/S3: ~6.0M vectors (index fits in 1.5 GB RAM)
  Total: ~2.9 GB RAM, well within 15.6 GB limit.

Run from d:/ml/coding/:
    python scripts/run_phase_c_semantic_blocking.py
"""

import faiss
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import joblib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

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

COUNTRY_POLICY = {
    "India":   {"t_s2": 0.65, "t_s3": 0.62, "margin": 0.18, "max_m": 7},
    "France":  {"t_s2": 0.78, "t_s3": 0.74, "margin": 0.15, "max_m": 6},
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


def embed_names(model: SentenceTransformer, names: List[str], batch_size: int = 512) -> np.ndarray:
    """Embed a list of names with MiniLM-L6-v2 in fp16."""
    print(f"  Embedding {len(names):,} names (batch={batch_size}, fp16)...", flush=True)
    t0 = time.time()
    embeddings = model.encode(
        names,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize for cosine via dot product
        show_progress_bar=True,
        precision="float16",
    )
    embeddings = embeddings.astype(np.float32)  # FAISS needs float32
    print(f"  Embedded {len(names):,} -> shape {embeddings.shape} in {time.time()-t0:.1f}s", flush=True)
    return embeddings


def build_faiss_index(embeddings: np.ndarray, n_list: int = 200) -> faiss.Index:
    """Build FAISS IVF flat index for approximate nearest-neighbor search."""
    dim = embeddings.shape[1]
    n = embeddings.shape[0]
    print(f"  Building FAISS IVFFlat index: {n:,} vectors, dim={dim}, n_list={n_list}...", flush=True)
    t0 = time.time()

    if n < 5000:
        # Small: use flat (exact) index
        index = faiss.IndexFlatIP(dim)
    else:
        # Large: use IVFFlat for speed
        actual_nlist = min(n_list, n // 40)  # rule of thumb: at least 40 vectors per cluster
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, actual_nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)

    index.add(embeddings)
    print(f"  FAISS index built: {index.ntotal:,} vectors in {time.time()-t0:.1f}s", flush=True)
    return index


def semantic_search(
    index: faiss.Index,
    query_vecs: np.ndarray,
    k: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run ANN search. Returns (scores [n,k], indices [n,k])."""
    if hasattr(index, "nprobe"):
        index.nprobe = min(20, index.nlist)
    scores, idx = index.search(query_vecs, k)
    return scores, idx


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_country_partition_c(
    country: str,
    s1_records: list,
    test_s2_path: Path,
    test_s3_path: Path,
    model_scorer: PairMatchingModel,
    minilm: SentenceTransformer,
    f_cand,
    all_predictions: dict,
    semantic_k: int = 30,
    residual_threshold: int = 2,
) -> None:
    """Full pipeline for one country: lexical blocking + semantic fallback + scoring + thresholding."""
    policy = get_policy(country)
    t_s2, t_s3, margin_delta, max_matches = policy["t_s2"], policy["t_s3"], policy["margin"], policy["max_m"]

    print(f"\n{'='*65}")
    print(f"  Country: {country} | {len(s1_records):,} entities")
    print(f"  Policy : T_S2={t_s2}, T_S3={t_s3}, Margin={margin_delta}, Max={max_matches}")
    print(f"{'='*65}")

    t0_country = time.time()
    n_entities = len(s1_records)
    STRATS = ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name",
              "B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]

    # PHASE C.1: Build lexical blocking index
    print(f"  Building {country} lexical index...", flush=True)
    t0_idx = time.time()
    indices = {s: defaultdict(set) for s in STRATS}
    cand_records: Dict[str, dict] = {}
    cand_id_ordered: List[str] = []  # ordering for FAISS index
    cand_names: List[str] = []        # normalized names for embedding

    for src_path in [test_s2_path, test_s3_path]:
        with open(src_path, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 4:
                    continue
                cid, n_raw, a_raw, c_raw = parts[0], parts[1], parts[2], parts[3]
                if c_raw.strip() != country:
                    continue
                norm_name = normalize_business_name(n_raw, strip_legal=True)
                cand_records[cid] = {
                    "entity_id": cid, "business_name": n_raw, "norm_name": norm_name,
                    "business_address": a_raw, "norm_addr": normalize_address(a_raw),
                    "country": c_raw, "numbers": extract_address_numbers(a_raw),
                }
                for strat, key_list in extract_blocking_keys_local(n_raw, a_raw, c_raw.strip()).items():
                    if strat in indices:
                        for k in key_list:
                            indices[strat][k].add(cid)
                cand_id_ordered.append(cid)
                cand_names.append(norm_name or n_raw)

    print(f"  Lexical index: {len(cand_records):,} candidates in {time.time()-t0_idx:.1f}s", flush=True)

    # Compute blocking keys for all S1 records
    for rec in s1_records:
        rec["bkeys"] = extract_blocking_keys_local(
            rec["business_name"], rec["business_address"], rec["country"]
        )

    # PHASE C.2: First-pass lexical blocking to identify residuals
    lexical_cands: Dict[str, Set[str]] = {}
    residual_eids: List[str] = []

    for rec in s1_records:
        eid = rec["entity_id"]
        cand_id_set = set()
        for strat in STRATS:
            for k in rec["bkeys"].get(strat, []):
                cand_id_set.update(indices[strat].get(k, []))
        lexical_cands[eid] = cand_id_set
        if len(cand_id_set) <= residual_threshold:
            residual_eids.append(eid)

    print(f"  Residuals (<=={residual_threshold} lexical cands): {len(residual_eids):,}/{n_entities:,} ({len(residual_eids)/n_entities*100:.1f}%)")

    # PHASE C.3: MiniLM semantic blocking for residuals
    if len(residual_eids) > 0 and len(cand_id_ordered) > 0:
        print(f"\n  Running MiniLM semantic blocking for {len(residual_eids):,} residuals...")

        # Embed candidates (once per country)
        cand_embeddings = embed_names(minilm, cand_names)
        faiss_index = build_faiss_index(cand_embeddings)
        del cand_embeddings  # free RAM after indexing
        gc.collect()

        # Embed residual S1 queries
        residual_s1_names = []
        for eid in residual_eids:
            rec = next(r for r in s1_records if r["entity_id"] == eid)
            residual_s1_names.append(rec["norm_name"] or rec["business_name"])

        query_vecs = embed_names(minilm, residual_s1_names)
        scores, nn_indices = semantic_search(faiss_index, query_vecs, k=semantic_k)
        del faiss_index, query_vecs
        gc.collect()

        # Add semantic candidates to lexical set
        semantic_added = 0
        for i, eid in enumerate(residual_eids):
            nn_cids = set()
            for j in range(scores.shape[1]):
                idx = nn_indices[i, j]
                if idx >= 0 and idx < len(cand_id_ordered) and scores[i, j] > 0.70:
                    nn_cids.add(cand_id_ordered[idx])
            new_cids = nn_cids - lexical_cands[eid]
            lexical_cands[eid].update(nn_cids)
            semantic_added += len(new_cids)

        print(f"  Semantic blocking added {semantic_added:,} new candidates to {len(residual_eids):,} residuals")

    # PHASE C.4: Score all candidates with the LightGBM classifier
    t0_infer = time.time()
    total_cands = 0
    singletons = 0
    BATCH_SIZE = 2500
    s1_lookup = {rec["entity_id"]: rec for rec in s1_records}

    for b_start in range(0, n_entities, BATCH_SIZE):
        b_records = s1_records[b_start: b_start + BATCH_SIZE]
        batch_feature_rows = []
        batch_slice_info = []
        current_offset = 0

        for rec in b_records:
            eid = rec["entity_id"]
            cand_id_list = list(lexical_cands.get(eid, set()))[:80]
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
            probs_batch = model_scorer.predict_proba(X_batch)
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
    del cand_records, indices, lexical_cands


def apply_global_dedup(all_predictions: dict) -> Tuple[dict, int]:
    print("\n--- GLOBAL 1-TO-1 TARGET DE-DUPLICATION ---")
    target_claims = defaultdict(list)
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
    print(f"  Dropped: {dropped:,} | Singletons after dedup: {total_singletons:,} ({total_singletons/len(clean_preds)*100:.2f}%)")
    return clean_preds, dropped


def main():
    total_start = time.time()
    print("=" * 80)
    print("PHASE C: MiniLM FAISS SEMANTIC BLOCKING + COUNTRY-TUNED THRESHOLDS + DEDUP")
    print("Expected improvement: F0.5 ~0.750 -> ~0.830+")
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

    # Load the LightGBM classifier (or Phase B model if available)
    phase_b_lgbm_path = project_root / "models" / "phase_b_lgbm_45.joblib"
    if phase_b_lgbm_path.exists():
        print(f"\nLoading Phase B LightGBM (45 features) from {phase_b_lgbm_path.name}...")
        lgbm_model = joblib.load(phase_b_lgbm_path)
        # Wrap for compatibility - will use raw predict_proba
        class ModelWrapper:
            def __init__(self, m): self.m = m
            def predict_proba(self, X):
                p = self.m.predict_proba(X)
                return p[:, 1] if len(p.shape) == 2 else p
        scorer = ModelWrapper(lgbm_model)
    else:
        print(f"\nLoading Model C (37 features) from {model_path.name}...")
        scorer = PairMatchingModel.load(str(model_path))
    print("  Scorer loaded.")

    # Load MiniLM
    print("\nLoading all-MiniLM-L6-v2 sentence transformer...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Using device: {device}")
    minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    if device == "cuda":
        minilm = minilm.half()  # fp16 for memory efficiency
    print("  MiniLM loaded.")

    # Read Test Source 1
    print(f"\nIngesting test Source 1...")
    t0_read = time.time()
    s1_ordered_ids = []
    s1_by_country = defaultdict(list)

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
    for c, records in sorted(s1_by_country.items(), key=lambda x: len(x[1])):
        pol = get_policy(c)
        print(f"    {c:10s}: {len(records):>9,} | T_S2={pol['t_s2']}, T_S3={pol['t_s3']}")

    f_cand = open(candidate_tsv_path, "w", encoding="utf-8")
    f_cand.write("source1_entity_id\tcandidate_entity_ids\n")
    all_predictions = {}

    country_order = sorted(s1_by_country.keys(), key=lambda c: len(s1_by_country[c]))
    for country in country_order:
        run_country_partition_c(
            country=country,
            s1_records=s1_by_country[country],
            test_s2_path=test_s2_path,
            test_s3_path=test_s3_path,
            model_scorer=scorer,
            minilm=minilm,
            f_cand=f_cand,
            all_predictions=all_predictions,
            semantic_k=30,
            residual_threshold=2,
        )
        del s1_by_country[country]
        gc.collect()

    f_cand.close()

    # Apply global dedup
    clean_preds, dropped = apply_global_dedup(all_predictions)

    total_matches = sum(len(v) for v in clean_preds.values())
    total_singletons = sum(1 for v in clean_preds.values() if len(v) == 0)
    print(f"\n  FINAL SUMMARY:")
    print(f"    Entities   : {len(clean_preds):,}")
    print(f"    Links      : {total_matches:,}")
    print(f"    Singletons : {total_singletons:,} ({total_singletons/len(clean_preds)*100:.2f}%)")

    # Write matching results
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
    print(f"\n{'='*60}")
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
        if res.returncode == 0:
            print(">>> OFFICIAL SUBMISSION STATUS: PASS <<<")
        else:
            print(f">>> FAIL (exit {res.returncode}) <<<")
            sys.exit(res.returncode)

    # Package
    submission_dir = project_root / "submission"
    submission_dir.mkdir(parents=True, exist_ok=True)
    zip_path = submission_dir / "PhaseC_MiniLM_FAISS_submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        zf.write(matching_tsv_path, "matching_results.tsv")
        zf.write(candidate_tsv_path, "candidate_pairs.tsv")
    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"\n  ZIP: {zip_path} ({size_mb:.1f} MB)")
    print(f"  SHA-256: {sha256_file(zip_path)}")

    print(f"\n{'='*80}")
    print(f"PHASE C COMPLETE in {time.time()-total_start:.1f}s")
    print(f"  Submit: {zip_path}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
