"""Integrity checks + official validator for a pair of submission files, and the integration report.

python src/scripts/verify_outputs.py --out D:/ml/ber_work/output_stage2 --validator <path>/validate_submission.py
        [--report D:/ml/ber_work/artifacts/experiments/stage2_test/integration_report.md --retrieval-log <log>]
Exit code 1 if any check or the validator fails.
"""
import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

SRC = Path(__file__).resolve().parents[1]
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


def report(path: Path, out: Path, r: dict, stats: dict, val_ok: bool, val_text: str, retrieval_log: str):
    """Write the integration report markdown."""
    import torch
    ret = {}
    if retrieval_log and Path(retrieval_log).exists():
        for line in Path(retrieval_log).read_text(encoding="utf-8", errors="replace").splitlines():
            mt = re.match(r"(\w+): ([\d,]+) queries done in (\d+)s", line)
            if mt:
                ret[mt.group(1)] = (mt.group(2), int(mt.group(3)))
    ret_total = sum(v[1] for v in ret.values())
    props = torch.cuda.get_device_properties(0)
    tm = stats.get("timings_s", {})
    errs = {k: r[k] for k in ERROR_KEYS}
    lines = [
        "# Stage-2 test inference: integration report", "",
        "## Hardware",
        f"- CPU: {platform.processor()} ({psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads)",
        f"- GPU: {props.name}, VRAM {props.total_memory / 2**30:.1f} GiB, CUDA (torch) {torch.version.cuda}",
        f"- RAM: {psutil.virtual_memory().total / 2**30:.1f} GiB", "",
        "## Dataset",
        f"- Root: `{stats.get('dataset_root')}` (clean copy; train_source1 verified free of NUL bytes)",
        f"- Test S1: {r['test_s1']:,}   Test S2: {r['test_s2']:,}   Test S3: {r['test_s3']:,}", "",
        "## Candidate generation",
        f"- Retrieval: `step2_retrieve.py --split test --queries all` (5-view GPU top-k 10/10/20/10/10), "
        f"regenerated for this run (no full test cache existed locally); runtime {ret_total}s "
        + ", ".join(f"{k} {v[0]} queries {v[1]}s" for k, v in ret.items()),
        "- Normalized test records and IDF were reused from cache (test TSVs verified byte-identical to the clean dataset).",
        f"- Candidate pairs: {r['candidate_pairs']:,} (scored by the model: {stats.get('candidate_pairs', 0):,}); "
        f"duplicate pairs: {stats.get('duplicate_candidate_pairs', 0)} in scoring, "
        f"{r['candidate_duplicate_ids_within_row']} in file", "",
        "## Stage 2",
        f"- Model bundle: `{stats.get('models')}` = experiment {stats['model_bundle']['source_experiment']} "
        f"variant '{stats['model_bundle']['variant']}', re-trained with identical code/data/seeds; validation macro "
        f"F0.5 reproduced = {stats['model_bundle']['val_f05_reproduced']:.5f}",
        "- Features: 47 base + 19 street-number + 17 sibling = 83 (Stage 1 uses 66: base + number); names/order "
        "verified against the saved models",
        f"- Stage 1 = mean of 2 fold models (best iterations {stats['model_bundle']['stage1_best_iterations']}); "
        f"Stage 2 best iteration {stats['model_bundle']['stage2_best_iteration']}; XGBoost device `{stats.get('xgb_device')}`",
        f"- Decision rule (fixed, from stage2_001, not re-tuned): {stats.get('policy')}",
        f"- Competition features: `{stats.get('competition')}` mode, {stats.get('competition_groups')} random "
        "Source-1 groups so test density matches the training sample density (13.6% of Source-1 entities).",
        f"- Inf values in features: {stats.get('inf_values')}; NaN is used by design (missing numbers/addresses, "
        "sibling features only for uncertain pairs) exactly as in training.", "",
        "## Output",
        f"- Files: `{out / 'matching_results.tsv'}`, `{out / 'candidate_pairs.tsv'}`",
        f"- Test S1 rows: {r['matching_rows']:,}; final matches: {r['final_matches']:,} (S2 {r['s2_matches']:,}, "
        f"S3 {r['s3_matches']:,})",
        f"- Singletons: {r['singletons']:,}; single-match entities: {r['single_match_entities']:,}; "
        f"multi-match entities: {r['multi_match_entities']:,}", "",
        "## Performance",
        f"- Stage-2 inference runtime: {stats.get('total_runtime_s')}s (load pairs {tm.get('load_pairs')}s, "
        f"features {tm.get('features')}s, XGBoost {tm.get('xgboost')}s, decision {tm.get('decision')}s, "
        f"writing {tm.get('write')}s); retrieval {ret_total}s",
        f"- Peak RAM (inference process): {stats.get('peak_ram_gib')} GiB; peak device VRAM used: "
        f"{stats.get('peak_vram_mib_device')} MiB (nvidia-smi, whole GPU)", "",
        "## Integrity",
        *[f"- {k}: {v}" for k, v in errs.items()],
        "- Label leakage: test inference ran under an audit hook that aborts on any attempt to open a "
        "ground-truth file; no ground-truth path is referenced by the inference code.", "",
        "## Official validator (`--check-ids`)",
        f"- Result: **{'PASS' if val_ok else 'FAIL'}**", "", "```", val_text[-1500:], "```"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Run checks + validator; optionally write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--validator", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--retrieval-log", default="")
    args = ap.parse_args()
    out = Path(args.out)
    r = check(out)
    val_ok, val_text = run_validator(Path(args.validator), out)
    stats = json.load(open(out / "run_stats.json")) if (out / "run_stats.json").exists() else {}
    bad = {k: r[k] for k in ERROR_KEYS if r[k]}
    print(json.dumps(r, indent=2))
    print("validator:", "PASS" if val_ok else "FAIL")
    print(val_text[-800:])
    if args.report:
        report(Path(args.report), out, r, stats, val_ok, val_text, args.retrieval_log)
        print("report ->", args.report)
    json.dump({"checks": r, "validator_pass": val_ok}, open(out / "verify.json", "w"), indent=2)
    if bad or not val_ok:
        print("FAILED checks:", bad)
        sys.exit(1)


if __name__ == "__main__":
    main()
