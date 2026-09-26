"""UPPER BOUND: GPU vector search FROM each entity's already-found TRUE matches (anchors) over all
targets (target->target 2-hop). Measures recall gain vs added candidates on the 30k validation sample."""
import os
import sys
import time
from multiprocessing import Pool

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import DATA, V2, WORKERS  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402
from ber.search import MultiViewSearch  # noqa: E402
from ber.vectors import Projector, vectorize  # noqa: E402

CUR = dict(n=10, a=10, c=20, k=10, d=10)
HOP = dict(n=5, a=5, c=10, k=5, d=5)


def main():
    tid = TargetIds("train")
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    z = np.load(V2 / "idf_train.npz")
    rows = []
    with Pool(WORKERS) as pool:
        proj = Projector({k: z[k] for k in z.files})
        for country in ("India", "US"):
            t0 = time.time()
            r = torch.load(V2 / "cand" / f"train_val30000_{country}.pt")
            q = np.array(r["q_ids"], dtype=object)
            base = pd.concat([pd.DataFrame({"qi": np.repeat(np.arange(len(q)), k),
                                            "t": r["views"][v]["idx"][:, :k].numpy().ravel()}) for v, k in CUR.items()])
            base = base.query("t >= 0").drop_duplicates()
            tg = pd.read_parquet(V2 / "norm" / f"train_targets_{country}.parquet")
            gpos = pd.Series(np.arange(len(tg)), index=tg.gidx.values)
            g0 = gt[gt.source1_entity_id.isin(set(q))]
            e0 = g0.assign(m=g0.matched_entity_ids.str.split(",")).explode("m")
            e0 = e0[e0.m.notna() & (e0.m != "")]
            qp0 = pd.Series(np.arange(len(q)), index=q)
            tr0 = pd.DataFrame({"qi": qp0.loc[e0.source1_entity_id].values, "t": tid.gidx(e0.m.values)})
            anc = tr0.merge(base, on=["qi", "t"]).drop_duplicates()
            anc["rank"] = anc.groupby("qi").cumcount()
            anc = anc[anc["rank"] < 3].reset_index(drop=True)
            aq = tg.iloc[gpos.loc[anc.t].values].reset_index(drop=True)
            srch = MultiViewSearch(vectorize(pool, proj, aq), HOP, qchunk=2048, tile=131072)
            for t_0 in range(0, len(tg), 1_000_000):
                tv = {k: v.cuda() for k, v in vectorize(pool, proj, tg.iloc[t_0:t_0 + 1_000_000]).items()}
                srch.add_block(tv, t_0)
                del tv
            torch.cuda.synchronize()
            hop = srch.result_cpu()
            gidx = torch.from_numpy(tg.gidx.values.copy())
            g = gt[gt.source1_entity_id.isin(set(q))]
            e = g.assign(m=g.matched_entity_ids.str.split(",")).explode("m")
            e = e[e.m.notna() & (e.m != "")]
            qpos = pd.Series(np.arange(len(q)), index=q)
            truth = pd.DataFrame({"qi": qpos.loc[e.source1_entity_id].values, "t": tid.gidx(e.m.values)})
            for top in (1, 2, 3):
                for kk in (2, 3, 5):
                    parts = []
                    sel = (anc["rank"] < top).values
                    for v, k in HOP.items():
                        kv = max(1, round(k * kk / 5))
                        i = hop[v][1][:, :kv].numpy()[sel]
                        gi = np.where(i >= 0, gidx.numpy()[np.clip(i, 0, None)], -1)
                        parts.append(pd.DataFrame({"qi": np.repeat(anc.qi.values[sel], kv), "t": gi.ravel()}))
                    exp = pd.concat(parts).query("t >= 0")
                    union = pd.concat([base, exp]).drop_duplicates()
                    rows.append({"country": country, "anchors": top, "hop_k_scale": kk, "true": len(truth),
                                 "found_base": truth.merge(base, on=["qi", "t"]).shape[0],
                                 "found": truth.merge(union, on=["qi", "t"]).shape[0],
                                 "cand_base": len(base), "cand": len(union), "queries": len(q)})
            print(f"{country}: {len(aq):,} anchor queries, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    s = df.groupby(["anchors", "hop_k_scale"])[["true", "found_base", "found", "cand_base", "cand", "queries"]].sum()
    s["recall_base"] = (s.found_base / s.true).round(4)
    s["recall"] = (s.found / s.true).round(4)
    s["cand_per_entity"] = (s.cand / s.queries).round(1)
    print("hop_k_scale 5 = n5 a5 c10 k5 d5 per anchor; 2 = n2 a2 c4 k2 d2")
    print(s[["recall_base", "recall", "cand_per_entity"]].to_string())


if __name__ == "__main__":
    main()
