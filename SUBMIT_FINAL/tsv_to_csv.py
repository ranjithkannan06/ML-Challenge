"""Convert matching_results.tsv (and optionally candidate_pairs.tsv) to CSV.

Usage:  python tsv_to_csv.py                      -> matching_results.csv next to this script
        python tsv_to_csv.py input.tsv output.csv

The ID-list column contains commas, so every value is written in double quotes (standard CSV),
which keeps the lists intact. Row count and content are checked after writing.
"""
import csv
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "matching_results.tsv"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".csv")

with open(src, encoding="utf-8", newline="") as fi, open(dst, "w", encoding="utf-8", newline="") as fo:
    r = csv.reader(fi, delimiter="\t", quoting=csv.QUOTE_NONE)
    w = csv.writer(fo, quoting=csv.QUOTE_ALL)
    n = 0
    for row in r:
        w.writerow(row)
        n += 1

# check: read the CSV back and compare with the TSV row by row
with open(src, encoding="utf-8", newline="") as a, open(dst, encoding="utf-8", newline="") as b:
    ta = csv.reader(a, delimiter="\t", quoting=csv.QUOTE_NONE)
    tb = csv.reader(b)
    same = all(x == y for x, y in zip(ta, tb))
print(f"{src.name} -> {dst.name}: {n:,} rows (incl. header), identical content: {same}")
