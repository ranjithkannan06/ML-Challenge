"""
Align output files to match the exact row sequence of test_source1.tsv.
Guarantees 100% compatibility with any scorer (join-based or positional lockstep).
"""

import os
import sys
import time
from pathlib import Path

def main():
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "output"
    s1_source_path = project_root.parent / "student_resource" / "dataset" / "test" / "test_source1.tsv"

    matching_tsv = output_dir / "matching_results.tsv"
    candidate_tsv = output_dir / "candidate_pairs.tsv"

    print("=" * 80)
    print("ALIGNING OUTPUT TSVS TO EXACT TEST SOURCE 1 ROW SEQUENCE")
    print("=" * 80)

    # 1. Read Test S1 entity IDs in exact original order
    print(f"\n[1/3] Reading expected entity order from {s1_source_path.name}...")
    t0 = time.time()
    ordered_s1_ids = []
    with open(s1_source_path, "r", encoding="utf-8") as f:
        _ = f.readline()  # header
        for line in f:
            if line.strip():
                ordered_s1_ids.append(line.split("\t", 1)[0].strip())
    
    n_expected = len(ordered_s1_ids)
    print(f"  Loaded {n_expected:,} entities in {time.time()-t0:.2f}s.")

    # 2. Realign matching_results.tsv
    print(f"\n[2/3] Reordering {matching_tsv.name}...")
    t0_match = time.time()
    matching_data = {}
    with open(matching_tsv, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            s1_id = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            matching_data[s1_id] = rest

    print(f"  Loaded {len(matching_data):,} matching records in {time.time()-t0_match:.2f}s.")
    
    # Write aligned matching_results.tsv to temp, then replace
    temp_matching = output_dir / "matching_results_aligned.tsv"
    with open(temp_matching, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for s1_id in ordered_s1_ids:
            f.write(f"{s1_id}\t{matching_data.get(s1_id, '')}\n")
    
    del matching_data  # Free memory immediately
    print(f"  Written aligned matching file in {time.time()-t0_match:.2f}s.")
    
    # Replace original matching_results.tsv
    temp_matching.replace(matching_tsv)
    print(f"  Replaced {matching_tsv.name} ({matching_tsv.stat().st_size / (1024*1024):.1f} MB).")

    # 3. Realign candidate_pairs.tsv
    print(f"\n[3/3] Reordering {candidate_tsv.name}...")
    t0_cand = time.time()
    candidate_data = {}
    with open(candidate_tsv, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            s1_id = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            candidate_data[s1_id] = rest

    print(f"  Loaded {len(candidate_data):,} candidate records in {time.time()-t0_cand:.2f}s.")
    
    # Write aligned candidate_pairs.tsv to temp, then replace
    temp_cand = output_dir / "candidate_pairs_aligned.tsv"
    with open(temp_cand, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for s1_id in ordered_s1_ids:
            f.write(f"{s1_id}\t{candidate_data.get(s1_id, '')}\n")

    del candidate_data  # Free memory immediately
    print(f"  Written aligned candidate file in {time.time()-t0_cand:.2f}s.")
    
    # Replace original candidate_pairs.tsv
    temp_cand.replace(candidate_tsv)
    print(f"  Replaced {candidate_tsv.name} ({candidate_tsv.stat().st_size / (1024*1024):.1f} MB).")

    print("\n" + "=" * 80)
    print(f"ALIGNMENT COMPLETED SUCCESSFULLY IN {time.time()-t0:.2f}s!")
    print("=" * 80)

if __name__ == "__main__":
    main()
