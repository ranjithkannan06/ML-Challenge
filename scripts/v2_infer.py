"""Test inference: features -> XGBoost -> decision policy -> submission TSVs.

python scripts/v2_infer.py
Writes output/matching_results.tsv and output/candidate_pairs.tsv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.business_entity_resolution.v2.decide import exclusive, select_expected_f, select_threshold  # noqa: E402
from src.business_entity_resolution.v2.config import MODELS, V2  # noqa: E402
from src.business_entity_resolution.v2.featurize import TargetIds, featurize, n_source2, target_table  # noqa: E402
from src.business_entity_resolution.v2.pairs import add_target_context, build_pairs  # noqa: E402
from src.business_entity_resolution.v2.strfeat import FEATURES  # noqa: E402

QCHUNK = 150_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="all")
    ap.add_argument("--out", default=str(ROOT / "output_v2"))
    args = ap.parse_args()
    t_start = time.time()
    policy = json.load(open(V2 / "policy.json"))
    print("policy:", policy, flush=True)
    bst = xgb.Booster()
    bst.load_model(MODELS / "v2_xgb.json")
    bst.set_param({"device": "cuda"})
    s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet").set_index("entity_id")
    tid = TargetIds("test")
    n_s2 = n_source2("test")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = {}
    cand_f = open(out_dir / "candidate_pairs.tsv", "w", encoding="utf-8", newline="\n")
    cand_f.write("source1_entity_id\tcandidate_entity_ids\n")
    seen = set()

    for f in sorted((V2 / "cand").glob(f"test_{args.tag}_*.pt")):
        country = f.stem.split("_")[-1]
        t0 = time.time()
        res = torch.load(f)
        q_ids = np.array(res["q_ids"], dtype=object)
        p = add_target_context(build_pairs(res))
        del res
        q_df = s1.loc[q_ids].reset_index()
        tg = target_table("test", country)
        scored = []
        for c0 in range(0, len(q_ids), QCHUNK):
            sub = p[(p.qi.values >= c0) & (p.qi.values < c0 + QCHUNK)]
            if len(sub) == 0:
                continue
            fe = featurize(sub, q_df, tg, n_s2)
            fe["p"] = bst.inplace_predict(fe[FEATURES])
            fe["tid"] = tid.ids(fe.t.values)
            fe["qid"] = q_ids[fe.qi.values]
            g = fe.groupby("qid", sort=False).tid.agg(",".join)
            cand_f.writelines(f"{q}\t{c}\n" for q, c in g.items())
            seen.update(g.index)
            scored.append(fe[["qid", "qi", "t", "tid", "p"]])
            print(f"  {country}: {min(c0 + QCHUNK, len(q_ids)):,}/{len(q_ids):,} queries "
                  f"{time.time() - t0:.0f}s", flush=True)
        d = pd.concat(scored, ignore_index=True)
        d["qkey"] = d.qi
        if policy["excl"]:
            d = exclusive(d)
        sel = (select_threshold(d, policy["param"]) if policy["rule"] == "thr"
               else select_expected_f(d, floor=policy["param"]))
        for q, tl in sel.groupby("qid", sort=False).tid.agg(",".join).items():
            matches[q] = tl
        print(f"{country}: {len(q_ids):,} queries, {len(sel):,} matches, "
              f"{len(q_ids) - sel.qid.nunique():,} predicted singletons, {time.time() - t0:.0f}s", flush=True)
        del p, d, scored, tg

    all_ids = s1.index.tolist()
    cand_f.writelines(f"{q}\t\n" for q in all_ids if q not in seen)
    cand_f.close()
    with open(out_dir / "matching_results.tsv", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("source1_entity_id\tmatched_entity_ids\n")
        fo.writelines(f"{q}\t{matches.get(q, '')}\n" for q in all_ids)
    print(f"wrote submission for {len(all_ids):,} entities in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
