"""Show real validation errors of the Stage-2 model: missed matches, wrong merges, blocking misses (read-only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(r"D:\ml\submission_v2\cloudwarrior_submission\code\business_entity_resolution\src")
sys.path.insert(0, str(SRC))
from ber.config import DATA  # noqa: E402
from ber.decide import select_expected_f  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402

d = pd.read_parquet(r"D:\ml\ber_work\artifacts\experiments\stage2_001\val_predictions.parquet")
d["qkey"] = pd.factorize(d.qid)[0]
d["p"] = d["+ Number + Sibling"]
sel = select_expected_f(d, floor=0.2)
d["sel"] = False
d.loc[sel.index, "sel"] = True
d["tid"] = TargetIds("train").ids(d.t.values.astype(np.int64))
gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
gt = gt[gt.source1_entity_id.isin(set(d.qid))]
gtp = gt.assign(tid=gt.matched_entity_ids.str.split(",")).explode("tid")
gtp = gtp[gtp.tid.notna() & (gtp.tid != "")]
blockmiss = gtp[~(gtp.source1_entity_id + gtp.tid).isin(set(d.qid + d.tid))]

rng = np.random.default_rng(5)
missed = d[(d.label == 1) & ~d.sel]
wrong = d[(d.label == 0) & d.sel]
pick = {"missed": missed.iloc[rng.choice(len(missed), 12, replace=False)],
        "wrong": wrong.iloc[rng.choice(len(wrong), 10, replace=False)],
        "block": blockmiss.iloc[rng.choice(len(blockmiss), 10, replace=False)]}
need_q = set(pick["missed"].qid) | set(pick["wrong"].qid) | set(pick["block"].source1_entity_id)
need_t = set(pick["missed"].tid) | set(pick["wrong"].tid) | set(pick["block"].tid)


def load(f, ids):
    out = []
    for c in pd.read_csv(DATA / "train" / f, sep="\t", dtype=str, keep_default_na=False, chunksize=500_000):
        out.append(c[c.entity_id.isin(ids)])
    return pd.concat(out).set_index("entity_id")


rec = pd.concat([load("train_source1.tsv", need_q), load("train_source2.tsv", need_t), load("train_source3.tsv", need_t)])
# true matches of the same S1 that WERE found, for context
found = d[(d.label == 1) & d.sel].groupby("qid").tid.first()
need_f = set(found.reindex(list(need_q)).dropna())
rec = pd.concat([rec, load("train_source2.tsv", need_f - set(rec.index)), load("train_source3.tsv", need_f - set(rec.index))])


def show(i):
    r = rec.loc[i] if i in rec.index else None
    return f"{i}: {r.business_name} | {r.business_address}" if r is not None else f"{i}: ?"


for kind, df in pick.items():
    print(f"\n==================== {kind.upper()} ====================")
    for _, r in df.iterrows():
        q = r.qid if kind != "block" else r.source1_entity_id
        print(f"S1  {show(q)}")
        if kind != "block":
            print(f"  -> {'TRUE match, NOT selected' if kind == 'missed' else 'WRONG match selected'} p={r.p:.3f}  {show(r.tid)}")
        else:
            print(f"  -> TRUE match never retrieved  {show(r.tid)}")
        if q in found.index and found[q] != (r.tid):
            print(f"     (a correctly found match: {show(found[q])})")
