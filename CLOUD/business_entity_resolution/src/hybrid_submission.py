"""Fallback: new V2 decisions for countries whose test probabilities are saved, previous submission for the rest.

python src/hybrid_submission.py --old <old matching_results.tsv> --out <dir>
Env: BER_ARTIFACTS / BER_DATA as for the pipeline. Only already-saved probabilities are used (no labels)."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import V2  # noqa: E402
from ber.decide import exclusive, select_expected_f, select_threshold  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="V2")
    args = ap.parse_args()
    pol = json.load(open(V2 / "models" / args.variant / "bundle.json"))["policy"]
    tid = TargetIds("test")
    s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet", columns=["entity_id", "country"])
    old = pd.read_csv(args.old, sep="\t", dtype=str).fillna("").set_index("source1_entity_id").matched_entity_ids
    new = {}
    done = []
    for f in sorted((V2 / "probs").glob(f"{args.variant}_*.parquet")):
        country = f.stem.split("_", 1)[1]
        d = pd.read_parquet(f)
        d["qkey"] = pd.factorize(d.qid)[0]
        if pol["excl"]:
            d = exclusive(d)
        sel = select_threshold(d, pol["param"]) if pol["rule"] == "thr" else select_expected_f(d, floor=pol["param"])
        sel = sel.assign(tid=tid.ids(sel.t.values.astype("int64")))
        new.update(sel.groupby("qid", sort=False).tid.agg(",".join).to_dict())
        done.append(country)
    use_new = s1.country.isin(done).values
    out = pd.DataFrame({"source1_entity_id": s1.entity_id.values})
    out["matched_entity_ids"] = [new.get(q, "") if n else old.get(q, "") for q, n in zip(s1.entity_id.values, use_new)]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(args.out) / "matching_results.tsv", sep="\t", index=False)
    print(f"new {args.variant} decisions for {done}; previous submission for the other countries; "
          f"{(out.matched_entity_ids != '').sum():,} of {len(out):,} S1 with matches")


if __name__ == "__main__":
    main()
