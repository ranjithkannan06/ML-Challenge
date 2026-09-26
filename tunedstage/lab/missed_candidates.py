"""Error lab: categorize every validation positive that retrieval misses (30k val entities, k up to 40).
Writes artifacts/reports/missed_candidate_analysis.csv + prints category shares and 2-hop potential."""
import re
import sys

import numpy as np
import pandas as pd
import torch
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import DATA, V2  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402

CUR = dict(n=10, a=10, c=20, k=10, d=10)
RE_IND = re.compile(r"[\u0900-\u0DFF]")
tid = TargetIds("train")
res = {c: torch.load(V2 / "cand" / f"train_val30000_{c}.pt") for c in ("India", "US")}
rows = []
for c, r in res.items():
    q = np.array(r["q_ids"], dtype=object)
    for v in r["views"]:
        idx = r["views"][v]["idx"].numpy()
        for kk in range(idx.shape[1]):
            rows.append(pd.DataFrame({"qid": q, "t": idx[:, kk], "view": v, "rank": kk}))
cand = pd.concat(rows, ignore_index=True)
cand = cand[cand.t >= 0]
cand["cur"] = cand["rank"] < cand.view.map(CUR)
found_cur = set(zip(cand.qid[cand.cur], cand.t[cand.cur]))
best_rank = cand.groupby(["qid", "t"])["rank"].min()

gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
gt = gt[gt.source1_entity_id.isin(set(cand.qid))]
e = gt.assign(tid=gt.matched_entity_ids.str.split(",")).explode("tid")
e = e[e.tid.notna() & (e.tid != "")].rename(columns={"source1_entity_id": "qid"})[["qid", "tid"]]
e["t"] = tid.gidx(e.tid.values)
e["found"] = [(q, t) in found_cur for q, t in zip(e.qid, e.t)]
e["rank_any_view"] = [best_rank.get((q, t), -1) for q, t in zip(e.qid, e.t)]
print(f"true pairs {len(e):,}; found at current k {e.found.mean():.4f}; missed {(~e.found).sum():,}")

norm = {s: pd.read_parquet(V2 / "norm" / f"train_{s}.parquet") for s in ("source1", "source2", "source3")}
raw = {s: pd.read_csv(DATA / "train" / f"train_{s}.tsv", sep="\t", dtype=str, keep_default_na=False)
       for s in ("source1", "source2", "source3")}
N1 = norm["source1"].set_index("entity_id")
R1 = raw["source1"].set_index("entity_id")
NT = pd.concat([norm["source2"], norm["source3"]], ignore_index=True)
RT = pd.concat([raw["source2"], raw["source3"]], ignore_index=True)

m = e[~e.found].copy()
sib = e[e.found].groupby("qid").t.apply(list)
m["n_true"] = m.qid.map(e.groupby("qid").size())
m["n_sib_found"] = m.qid.map(sib.map(len)).fillna(0).astype(int)
qn, qa = N1.name_n.reindex(m.qid).fillna("").values, N1.addr_n.reindex(m.qid).fillna("").values
tn, ta = NT.name_n.values[m.t.values], NT.addr_n.fillna("").values[m.t.values]
m["name_sim"] = cpdist(qn, tn, scorer=fuzz.token_set_ratio, workers=-1)
m["addr_sim"] = cpdist(qa, ta, scorer=fuzz.token_set_ratio, workers=-1)
m["t_addr_empty"] = ta == ""
m["t_script"] = [bool(RE_IND.search(x)) for x in RT.business_name.values[m.t.values]]
# best similarity to an already-found true sibling (2-hop potential)
bn, ba = [], []
for q, t in zip(m.qid, m.t):
    s = sib.get(q, [])
    if not s:
        bn.append(np.nan); ba.append(np.nan); continue
    tnm, tad = NT.name_n.values[t], NT.addr_n.fillna("").values[t]
    bn.append(max(fuzz.token_set_ratio(tnm, NT.name_n.values[j]) for j in s))
    ba.append(max(fuzz.token_set_ratio(tad, NT.addr_n.fillna("").values[j]) if tad else 0 for j in s))
m["sib_name_sim"], m["sib_addr_sim"] = bn, ba
m["sibling_closer"] = (np.fmax(m.sib_name_sim - m.name_sim, m.sib_addr_sim - m.addr_sim) >= 15).fillna(False)
m["category"] = np.select(
    [m.rank_any_view >= 0, m.t_addr_empty, m.t_script, (m.name_sim < 40) & (m.addr_sim >= 70),
     (m.name_sim >= 80) & (m.addr_sim < 60), m.name_sim < 80],
    ["retrieval_rank_failure(k<=40)", "missing_address", "transliteration", "alias_name(same address)",
     "address_corruption", "name_corruption/typo"], "other")
m["s1_raw"] = (R1.business_name.reindex(m.qid).values + " | " + R1.business_address.reindex(m.qid).values)
m["t_raw"] = RT.business_name.values[m.t.values] + " | " + RT.business_address.values[m.t.values]
m.to_csv(r"D:\ml\ber_work\artifacts\reports\missed_candidate_analysis.csv", index=False)
print("\ncategory shares of missed pairs:")
print(pd.DataFrame({"n": m.category.value_counts(), "share": m.category.value_counts(normalize=True).round(3)}))
print(f"\nmissed pairs whose entity has >=1 found sibling: {(m.n_sib_found > 0).mean():.3f}")
print(f"missed pairs closer to a found sibling than to the reference (>=15 pts): {m.sibling_closer.mean():.3f}")
print(f"missed pairs with sibling name or address similarity >= 90: {((m.sib_name_sim >= 90) | (m.sib_addr_sim >= 90)).mean():.3f}")
print("\nby category: share with a close sibling (>=90 name or address)")
print(m.assign(close=(m.sib_name_sim >= 90) | (m.sib_addr_sim >= 90)).groupby("category").close.mean().round(3))
for cat in m.category.value_counts().index[:6]:
    print(f"\n--- {cat}")
    for _, r in m[m.category == cat].sample(min(3, (m.category == cat).sum()), random_state=1).iterrows():
        print(f"  S1: {r.s1_raw[:110]}\n  T : {r.t_raw[:110]}  (name {r.name_sim:.0f} addr {r.addr_sim:.0f} "
              f"sib_name {r.sib_name_sim} sib_addr {r.sib_addr_sim})")
