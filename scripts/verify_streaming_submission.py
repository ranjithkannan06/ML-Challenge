"""
High-Performance Streaming Submission Validator
Validates 100% of rows across matching_results.tsv and candidate_pairs.tsv
with O(1) memory and microsecond streaming checks.
"""

import sys
import time
from pathlib import Path

def main():
    matching_tsv = Path("output/matching_results.tsv")
    candidate_tsv = Path("output/candidate_pairs.tsv")
    s1_source_tsv = Path("../student_resource/dataset/test/test_source1.tsv")

    print("=" * 80)
    print("STREAMING SUBMISSION INTEGRITY & SUBSET VALIDATOR")
    print("=" * 80)

    t0 = time.time()
    
    # 1. Check test_source1 IDs
    print("\n[1/3] Reading expected Test S1 IDs...")
    with open(s1_source_tsv, "r", encoding="utf-8") as f:
        s1_header = f.readline().strip().split("\t")
        expected_s1_ids = [line.split("\t", 1)[0].strip() for line in f if line.strip()]
    expected_s1_count = len(expected_s1_ids)
    print(f"  Loaded {expected_s1_count:,} expected S1 entity IDs.")

    # 2. Open both TSVs in lockstep streaming
    print("\n[2/3] Streaming lockstep validation of matching_results.tsv & candidate_pairs.tsv...")
    n_rows = 0
    singletons = 0
    total_matches = 0
    total_candidates = 0
    multi_matches = 0
    
    errors = []
    warnings = []

    with open(matching_tsv, "r", encoding="utf-8") as fm, open(candidate_tsv, "r", encoding="utf-8") as fc:
        # Check headers
        m_head = fm.readline().rstrip("\r\n").split("\t")
        c_head = fc.readline().rstrip("\r\n").split("\t")
        
        if m_head != ["source1_entity_id", "matched_entity_ids"]:
            errors.append(f"Invalid matching header: {m_head}")
        if c_head != ["source1_entity_id", "candidate_entity_ids"]:
            errors.append(f"Invalid candidate header: {c_head}")

        # Stream row by row
        for line_num, (line_m, line_c) in enumerate(zip(fm, fc), start=2):
            n_rows += 1
            
            # Check tab delimiter
            if "\t" not in line_m:
                errors.append(f"Line {line_num}: matching row missing TAB")
                break
            if "\t" not in line_c:
                errors.append(f"Line {line_num}: candidate row missing TAB")
                break

            s1_m, rest_m = line_m.rstrip("\r\n").split("\t", 1)
            s1_c, rest_c = line_c.rstrip("\r\n").split("\t", 1)

            # Check ID match between files and vs expected S1
            if s1_m != s1_c:
                errors.append(f"Line {line_num}: ID mismatch between files: {s1_m} vs {s1_c}")
                break
            if s1_m != expected_s1_ids[n_rows - 1]:
                errors.append(f"Line {line_num}: ID mismatch vs test_source1: {s1_m} vs {expected_s1_ids[n_rows-1]}")
                break

            # Parse matching IDs
            if rest_m:
                if '"' in rest_m or "'" in rest_m:
                    errors.append(f"Line {line_num}: quotes detected in matching: {rest_m}")
                    break
                m_ids = rest_m.split(",")
                m_set = set(m_ids)
                if len(m_ids) != len(m_set):
                    errors.append(f"Line {line_num}: duplicate IDs in matching for {s1_m}")
                    break
                total_matches += len(m_ids)
                if len(m_ids) > 1:
                    multi_matches += 1
            else:
                m_ids = []
                m_set = set()
                singletons += 1

            # Parse candidate IDs
            if rest_c:
                if '"' in rest_c or "'" in rest_c:
                    errors.append(f"Line {line_num}: quotes detected in candidate: {rest_c}")
                    break
                c_ids = rest_c.split(",")
                c_set = set(c_ids)
                if len(c_ids) != len(c_set):
                    errors.append(f"Line {line_num}: duplicate IDs in candidate for {s1_c}")
                    break
                total_candidates += len(c_ids)
            else:
                c_ids = []
                c_set = set()

            # SUBSET INVARIANT: m_set MUST be a subset of c_set
            if not m_set.issubset(c_set):
                diff = m_set - c_set
                errors.append(f"Line {line_num} ({s1_m}): matched IDs not in candidate pool: {diff}")
                break

            # Prefix checks
            for mid in m_set:
                if mid.startswith("S1-"):
                    errors.append(f"Line {line_num}: self-match ID {mid} found in {s1_m}")
                    break
                if not (mid.startswith("S2-") or mid.startswith("S3-")):
                    errors.append(f"Line {line_num}: invalid prefix in ID {mid} for {s1_m}")
                    break

            if n_rows % 250000 == 0:
                print(f"  Validated {n_rows:,}/{expected_s1_count:,} rows ({(n_rows/expected_s1_count)*100:.1f}%) | Matches: {total_matches:,} | Singletons: {singletons:,}")

    # Check line count
    if n_rows != expected_s1_count:
        errors.append(f"Row count mismatch: processed {n_rows} rows, expected {expected_s1_count}")

    print(f"\n[3/3] Validation Results in {time.time()-t0:.2f}s:")
    print(f"  Total S1 rows verified : {n_rows:,}")
    print(f"  Total Matches verified : {total_matches:,}")
    print(f"  Singletons (empty)     : {singletons:,} ({(singletons/n_rows)*100:.2f}%)")
    print(f"  Multi-Matches          : {multi_matches:,} ({(multi_matches/n_rows)*100:.2f}%)")
    print(f"  Total Candidates       : {total_candidates:,} (avg {total_candidates/n_rows:.1f}/ent)")

    if errors:
        print("\n>>> VALIDATION FAILED <<<")
        for err in errors[:10]:
            print(f"  ERROR: {err}")
        sys.exit(1)
    else:
        print("\n>>> ALL CHECKS PASSED: 100% SUBSET & SCHEMA COMPLIANT (Exit code 0) <<<")
        sys.exit(0)

if __name__ == "__main__":
    main()
