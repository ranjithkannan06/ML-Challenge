"""Integrity checks + official validator for a pair of submission files, and the integration report.

python src/verify.py --out results/output_V1 --validator work/utils/validate_submission.py
Exit code 1 if any check or the validator fails.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import DATA  # noqa: E402


def id_table(path: Path) -> np.ndarray:
    """Sorted numeric parts of the entity ids of one test source file."""
    ids = pd.read_csv(path, sep="\t", usecols=["entity_id"], dtype=str).entity_id
    return np.sort(ids.str.slice(3).astype(np.int64).values)


def read_lists(path: Path, col: str) -> pd.DataFrame:
    """Read a submission TSV keeping empty ID lists as ''."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)[["source1_entity_id", col]]


def list_checks(df: pd.DataFrame, col: str, known: dict) -> dict:
    """Per-chunk ID-list checks: pairs, within-row duplicates, bad prefixes, nonexistent IDs, malformed lists."""
    ex = df[col].str.split(",").explode()
    ex = ex[ex.notna() & (ex != "")]
    r = {"pairs": len(ex), "duplicate_ids_within_row": int(len(ex) - ex.groupby(level=0).nunique().sum())}
    pref = ex.str.slice(0, 3)
    r["invalid_prefix"] = int((~pref.isin(["S2-", "S3-"])).sum())
    bad = 0
    for p, arr in known.items():
        n = pd.to_numeric(ex[pref == p].str.slice(3), errors="coerce")
        bad += int(n.isna().sum())
        v = n.dropna().astype(np.int64).values
        pos = np.clip(np.searchsorted(arr, v), 0, len(arr) - 1)
        bad += int((arr[pos] != v).sum())
    r["nonexistent_ids"] = bad
    r["malformed_lists"] = int(df[col].str.contains(r"(?:^,|,$|,,|\s)", regex=True).sum())
    return r


def check(out: Path, chunk: int = 100_000) -> dict:
    """All integrity checks; returns a dict of counts (errors are counts > 0). Files are read in chunks."""
    s1 = pd.read_csv(DATA / "test" / "test_source1.tsv", sep="\t", usecols=["entity_id"], dtype=str).entity_id
    known = {"S2-": id_table(DATA / "test" / "test_source2.tsv"), "S3-": id_table(DATA / "test" / "test_source3.tsv")}
    r = {"test_s1": len(s1), "test_s2": len(known["S2-"]), "test_s3": len(known["S3-"])}
    m = read_lists(out / "matching_results.tsv", "matched_entity_ids")
    mm = m.set_index("source1_entity_id").matched_entity_ids
    mm = mm[~mm.index.duplicated()]
    miss = 0
    for name, path, col in (("matching", out / "matching_results.tsv", "matched_entity_ids"),
                            ("candidate", out / "candidate_pairs.tsv", "candidate_entity_ids")):
        acc, ids = {}, []
        for df in pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, chunksize=chunk):
            df = df[["source1_entity_id", col]]
            ids.append(df.source1_entity_id)
            for k, v in list_checks(df, col, known).items():
                acc[k] = acc.get(k, 0) + v
            if name == "candidate":
                a = mm.reindex(df.source1_entity_id).fillna("").values
                for x, y in zip(a, df[col].values):
                    if x:
                        miss += len(set(x.split(",")) - set(y.split(",")))
        ids = pd.concat(ids, ignore_index=True)
        r[f"{name}_rows"] = len(ids)
        r[f"{name}_duplicate_s1_rows"] = int(ids.duplicated().sum())
        r[f"{name}_missing_s1"] = int((~s1.isin(ids)).sum())
        r[f"{name}_unknown_s1"] = int((~ids.isin(s1)).sum())
        r.update({f"{name}_{k}": v for k, v in acc.items()})
    r["final_matches_missing_from_candidates"] = miss
    k = mm.str.count(",").add(1).where(mm != "", 0)
    ex = mm[mm != ""].str.split(",").explode()
    r.update({"final_matches": int(k.sum()), "singletons": int((k == 0).sum()), "single_match_entities": int((k == 1).sum()),
              "multi_match_entities": int((k > 1).sum()), "s2_matches": int(ex.str.startswith("S2-").sum()),
              "s3_matches": int(ex.str.startswith("S3-").sum())})
    return r


ERROR_KEYS = ["matching_duplicate_s1_rows", "matching_missing_s1", "matching_unknown_s1", "matching_duplicate_ids_within_row",
              "matching_invalid_prefix", "matching_nonexistent_ids", "matching_malformed_lists", "candidate_duplicate_s1_rows",
              "candidate_missing_s1", "candidate_unknown_s1", "candidate_duplicate_ids_within_row", "candidate_invalid_prefix",
              "candidate_nonexistent_ids", "candidate_malformed_lists", "final_matches_missing_from_candidates"]


def run_validator(validator: Path, out: Path) -> tuple:
    """Run the official validator unmodified with --check-ids; return (passed, output)."""
    cmd = [sys.executable, str(validator), "--matching", str(out / "matching_results.tsv"),
           "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(DATA / "test"), "--check-ids"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = (p.stdout + p.stderr).strip()
    return p.returncode == 0 and "PASS" in text, text


def main():
    """Run integrity checks + the official validator on one output folder; exit 1 on any failure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--validator", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    r = check(out)
    val_ok, val_text = run_validator(Path(args.validator), out)
    bad = {k: r[k] for k in ERROR_KEYS if r[k]}
    print(json.dumps(r, indent=2))
    print("validator:", "PASS" if val_ok else "FAIL")
    print(val_text[-800:])
    json.dump({"checks": r, "errors": bad, "validator_pass": val_ok, "validator_output": val_text[-1500:]},
              open(out / "verify.json", "w"), indent=2)
    if bad or not val_ok:
        print("FAILED checks:", bad)
        sys.exit(1)


if __name__ == "__main__":
    main()
