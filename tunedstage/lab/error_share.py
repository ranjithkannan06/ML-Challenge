"""Share of validation errors per pattern (script, legal form, empty address), read-only."""
import re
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
need_q, need_t = set(d.qid), set(d.tid)


def load(f, ids):
    out = []
    for c in pd.read_csv(DATA / "train" / f, sep="\t", dtype=str, keep_default_na=False, chunksize=1_000_000):
        out.append(c[c.entity_id.isin(ids)])
    return pd.concat(out).set_index("entity_id")


s1 = load("train_source1.tsv", need_q)
tg = pd.concat([load("train_source2.tsv", need_t), load("train_source3.tsv", need_t)])
RE_IND = re.compile(r"[\u0900-\u0DFF]")
LF = [("pvtltd", r"\b(pvt|private|pv t|prívate)\b.*\b(ltd|limited|límited)\b"), ("llp", r"\bl\.?l\.?p\b"),
      ("llc", r"\bl\.?l\.?c\b"), ("pllc", r"\bp\.?l\.?l\.?c\b"), ("inc", r"\b(inc|incorporated)\b"),
      ("corp", r"\b(corp|corporation)\b"), ("lp", r"\bl\.?p\b"), ("ltd", r"\b(ltd|limited)\b"),
      ("plc", r"\bplc\b"), ("co", r"\b(co|company)\b")]


def lf(s):
    s = s.lower()
    for k, rx in LF:
        if re.search(rx, s):
            return k
    return ""


d["t_script"] = tg.business_name.reindex(d.tid).fillna("").map(lambda s: bool(RE_IND.search(s))).values
d["q_lf"] = s1.business_name.reindex(d.qid).map(lf).values
d["t_lf"] = tg.business_name.reindex(d.tid).fillna("").map(lf).values
d["lf_conflict"] = (d.q_lf != "") & (d.t_lf != "") & (d.q_lf != d.t_lf)
d["t_addr_empty"] = tg.business_address.reindex(d.tid).fillna("").str.strip().isin(["", "<NULL>", "N/A"]).values
d["missed"] = (d.label == 1) & ~d.sel
d["wrong"] = (d.label == 0) & d.sel
for col in ["t_script", "lf_conflict", "t_addr_empty"]:
    m = d[col]
    print(f"{col:14} share of all pairs {m.mean():6.1%} | of positives {m[d.label == 1].mean():6.1%} | "
          f"of MISSED {m[d.missed].mean():6.1%} | of WRONG {m[d.wrong].mean():6.1%} | "
          f"miss rate {d.missed[m & (d.label == 1)].mean():.3f} vs {d.missed[~m & (d.label == 1)].mean():.3f}")
lc = d[d.lf_conflict]
print(f"legal-form conflict pairs: {len(lc):,}, positive rate {lc.label.mean():.3f} (non-conflict both-present: "
      f"{d[(d.q_lf != '') & (d.t_lf != '') & ~d.lf_conflict].label.mean():.3f})")
print("missed", int(d.missed.sum()), "wrong", int(d.wrong.sum()))
