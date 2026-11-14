"""Builds SUBMIT_STRICT085/matching_results.tsv: the V2 model's saved test probabilities with a stricter
decision threshold (0.85 instead of 0.75), exclusivity on (each record goes to its most likely Source-1 entity).
No retraining and no labels: it only re-decides from probabilities saved by the v5 laptop run.

Run:  python make_strict_submission.py [threshold]        (default 0.85)
Then: python D:/ml/data_orig/utils/validate_submission.py --matching matching_results.tsv \
          --test-dir D:/ml/data_orig/dataset/test --check-ids
"""
import os
import sys
from pathlib import Path

CODE = Path(r"D:\ml\coding\CLOUD\business_entity_resolution\src")
os.environ.setdefault("BER_ARTIFACTS", r"D:\ml\laptop_v5\work\artifacts")
os.environ.setdefault("BER_DATA", r"D:\ml\data_orig\dataset")
sys.path.insert(0, str(CODE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ber.config import V2  # noqa: E402
from ber.decide import exclusive, select_threshold  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402

THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.85
OUT = Path(__file__).resolve().parent / "matching_results.tsv"

tid = TargetIds("test")
s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet", columns=["entity_id"])
matches = {}
for f in sorted((V2 / "probs").glob("V2_*.parquet")):          # V2_France / V2_India / V2_US: (qid, t, p)
    d = pd.read_parquet(f)
    d["qkey"] = pd.factorize(d.qid)[0]
    sel = select_threshold(exclusive(d), THRESHOLD).copy()     # exclusivity, then p >= threshold
    sel["tid"] = tid.ids(sel.t.values.astype(np.int64))        # record index -> S2/S3 entity id
    matches.update(sel.groupby("qid", sort=False).tid.agg(",".join).to_dict())
    print(f"{f.stem}: {len(sel):,} matches", flush=True)

out = pd.DataFrame({"source1_entity_id": s1.entity_id.values})  # every test S1 entity, empty if no match
out["matched_entity_ids"] = [matches.get(q, "") for q in out.source1_entity_id.values]
out.to_csv(OUT, sep="\t", index=False)
print(f"written {OUT} (threshold {THRESHOLD})")
