"""Candidate recovery experiment: expand each entity's candidates with records that share an EXACT normalized
address or name with its top retrieved candidates (anchors). Measures recall gain vs added candidates."""
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import DATA, V2  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402

CUR = dict(n=10, a=10, c=20, k=10, d=10)
tid = TargetIds("train")
gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
out = []
for country in ("India", "US"):
    r = torch.load(V2 / "cand" / f"train_val30000_{country}.pt")
    q = np.array(r["q_ids"], dtype=object)
    base, anchors = [], {}
    for v, k in CUR.items():
        idx = r["views"][v]["idx"][:, :k].numpy()
        base.append(pd.DataFrame({"qi": np.repeat(np.arange(len(q)), k), "t": idx.ravel()}))
    base = pd.concat(base).query("t >= 0").drop_duplicates()
    cidx = r["views"]["c"]["idx"].numpy()
    tg = pd.read_parquet(V2 / "norm" / f"train_targets_{country}.parquet", columns=["gidx", "name_n", "addr_n"])
    tg = tg.set_index("gidx")
    g = gt[gt.source1_entity_id.isin(set(q))]
    e = g.assign(m=g.matched_entity_ids.str.split(",")).explode("m")
    e = e[e.m.notna() & (e.m != "")]
    qpos = pd.Series(np.arange(len(q)), index=q)
    truth = pd.DataFrame({"qi": qpos.loc[e.source1_entity_id].values, "t": tid.gidx(e.m.values)})
    n_true = len(truth)
    found0 = truth.merge(base, on=["qi", "t"]).shape[0]
    for key in ("addr_n", "name_n"):
        grp = tg.reset_index().groupby(key).gidx
        sizes = grp.transform("size")
        tg[f"{key}_size"] = sizes.values
    for top in (1, 3, 5):
        a = pd.DataFrame({"qi": np.repeat(np.arange(len(q)), top), "t": cidx[:, :top].ravel()}).query("t >= 0")
        for keys in (("addr_n",), ("name_n",), ("addr_n", "name_n")):
            for cap in (10, 30):
                parts = []
                for key in keys:
                    ak = a.assign(key=tg[key].reindex(a.t).values, size=tg[f"{key}_size"].reindex(a.t).values)
                    ak = ak[(ak.key != "") & ak.key.notna() & (ak["size"] <= cap)]
                    tk = tg[[key]].reset_index().rename(columns={key: "key", "gidx": "t2"})
                    tk = tk[tk.key.isin(set(ak.key))]
                    parts.append(ak.merge(tk, on="key")[["qi", "t2"]].rename(columns={"t2": "t"}))
                exp = pd.concat(parts).drop_duplicates()
                union = pd.concat([base, exp]).drop_duplicates()
                found = truth.merge(union, on=["qi", "t"]).shape[0]
                out.append({"country": country, "anchors": top, "keys": "+".join(keys), "cap": cap,
                            "true": n_true, "found_base": found0, "found": found,
                            "cand_base": len(base), "cand": len(union), "queries": len(q)})
    print(country, "done", flush=True)
df = pd.DataFrame(out)
s = df.groupby(["anchors", "keys", "cap"])[["true", "found_base", "found", "cand_base", "cand", "queries"]].sum()
s["recall_base"] = (s.found_base / s.true).round(4)
s["recall"] = (s.found / s.true).round(4)
s["cand_per_entity"] = (s.cand / s.queries).round(1)
s["base_cand_per_entity"] = (s.cand_base / s.queries).round(1)
print(s[["recall_base", "recall", "base_cand_per_entity", "cand_per_entity"]].to_string())
