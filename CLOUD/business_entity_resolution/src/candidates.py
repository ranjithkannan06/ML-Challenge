"""Phase: candidate union (layer 1). Per split and country, merges
  1a forward lexical search (retrieve.py output: S1 -> records, 5 views)
  1b reverse lexical search (record -> its top S1 in the name / address / combined / skeleton+address views)
  1c neural bi-encoder search, both directions (if the neural phase ran)
  1d second hop (the entity's top forward candidates -> their nearest records)
  1e name-only channel for records with an empty address (exact / skeleton name keys)
into one deduplicated pair table with channel flags and scores recomputed for every pair.
For the train split it also reports candidate recall (gate G1) on the validation + holdout entities.

Memory: records are processed in blocks (BER_CAND_BLOCK, default 1M), so peak RAM stays well under 16 GB
even for the largest country; lexical vectors of records are computed twice (edges pass, scores pass).
Writes {BER_ARTIFACTS}/cand/union_{split}_{country}.parquet (+ _qids.parquet) and <results>/recall_{split}.json
python src/candidates.py --split train
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
if __name__ == "__main__":  # heavy imports only in the main process: hashing workers stay small (Windows spawn)
    import numpy as np
    import pandas as pd
    import torch
    from ber.config import DATA, SPLITS, V2, WORKERS
    from ber.featurize import TargetIds
    from ber.pairs import NOT_IN_VIEW, build_pairs
    from ber.sets import choose_sets
    from ber.topk import pair_dot, topk_search
    from ber.vectors import Projector, vectorize
    RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))
try:  # smaller record blocks on 16-24 GB machines
    import psutil
    _ram = psutil.virtual_memory().total
except Exception:
    _ram = 64 * 2**30
BLOCK = int(os.environ.get("BER_CAND_BLOCK", 1_000_000 if _ram > 24 * 2**30 else 400_000))
CH_FEATURES = ["f_fwd", "f_rev", "rev_best", "f_hop", "hop_score", "f_nn", "nn_score", "nn_rank_q", "nn_rank_t",
               "f_key", "n_src"]
RANKS = ["rank_n", "rank_a", "rank_c", "rank_k", "rank_d"]


def view(v: dict, name: str):
    """Matrix and score scale of one view: n, a (single kinds), c = [name|addr] / 2, d = [skel|addr] / 2."""
    if name == "n":
        return v["name"], 1.0
    if name == "a":
        return v["addr"], 1.0
    if name == "c":
        return torch.cat([v["name"], v["addr"]], 1), 0.5
    return torch.cat([v["skel"], v["addr"]], 1), 0.5


def keyed(qi: np.ndarray, trow: np.ndarray) -> np.ndarray:
    return qi.astype(np.int64) << 32 | trow.astype(np.int64)


def merge_topk(bs, bi, s, i, off: int, k: int):
    """Merge a block's top-k (local indices + off) into the running top-k."""
    i = i.long()
    i = torch.where(i >= 0, i + off, i)
    if bs is None:
        return s, i
    v2, i2 = torch.cat([bs, s], 1), torch.cat([bi, i], 1)
    v, j = torch.topk(v2.float(), min(k, v2.shape[1]), dim=1)
    return v.half(), i2.gather(1, j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--rev-ks", default="c=2,d=2,n=1,a=1", help="reverse top-k per view ('' disables)")
    ap.add_argument("--hop-anchors", type=int, default=2, help="forward combined-view ranks used as second-hop anchors (0 disables)")
    ap.add_argument("--hop-k", type=int, default=6)
    ap.add_argument("--nn-k", type=int, default=20, help="neural forward top-k (S1 -> records)")
    ap.add_argument("--nn-rev-k", type=int, default=2, help="neural reverse top-k (record -> S1)")
    ap.add_argument("--key-cap", type=int, default=20, help="name keys shared by more S1 entities are ignored (0 disables)")
    ap.add_argument("--fit", type=int, default=300_000)
    ap.add_argument("--val", type=int, default=40_000)
    ap.add_argument("--hold", type=int, default=40_000)
    ap.add_argument("--aux", type=int, default=150_000)
    ap.add_argument("--country", default="", help="internal: process only this country (one process per country)")
    args = ap.parse_args()
    if not args.country:  # run every country in its own process so memory is fully released in between
        import subprocess
        files = sorted((V2 / "cand").glob(f"{args.split}_all_*.pt"))
        for f in files:
            c = f.stem.split("_")[-1]
            rc = subprocess.call([sys.executable, "-u", __file__] + sys.argv[1:] + ["--country", c])
            if rc:
                sys.exit(rc)
        if args.split == "train":
            rs = {}
            for f in sorted(RESULTS.glob("recall_train_*.json")):
                rs[f.stem.split("_")[-1]] = json.load(open(f))
            if rs:
                tot = {k: sum(r[k] for r in rs.values()) for k in ("true_pairs", "forward_found", "union_found")}
                rs["overall"] = {"forward_recall": tot["forward_found"] / tot["true_pairs"],
                                 "union_recall": tot["union_found"] / tot["true_pairs"], **tot}
                json.dump(rs, open(RESULTS / "recall_train.json", "w"), indent=2)
                print(f"G1 candidate recall: forward {rs['overall']['forward_recall']:.4f} -> union "
                      f"{rs['overall']['union_recall']:.4f} (target >= 0.995)", flush=True)
        return
    t_all = time.time()
    rev_ks = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.rev_ks.split(",") if kv}
    split = args.split
    cols = ["entity_id", "name_n", "name_k", "addr_n"]   # only what retrieval needs (keeps RAM low)
    s1 = pd.read_parquet(V2 / "norm" / f"{split}_source1.parquet", columns=cols).set_index("entity_id")
    z = np.load(V2 / f"idf_{split}.npz")
    recall = {}
    if split == "train":
        sets = choose_sets(s1.index.to_series(), SPLITS, args.fit, args.val, args.hold, args.aux)
        evals = sets["val"] | sets["hold"]
        gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
        gt = gt[gt.source1_entity_id.isin(evals)]
        e = gt.assign(m=gt.matched_entity_ids.str.split(",")).explode("m")
        truth = e[e.m.notna() & (e.m != "")]
        tid = TargetIds("train")
    with Pool(WORKERS) as pool:
        proj = Projector({k: z[k] for k in z.files})
        for f in sorted((V2 / "cand").glob(f"{split}_all_{args.country}.pt")):
            country = f.stem.split("_")[-1]
            dst = V2 / "cand" / f"union_{split}_{country}.parquet"
            if dst.exists():
                print("skip", dst.name, flush=True)
                continue
            t0 = time.time()
            res = torch.load(f)
            q_ids = np.array(res["q_ids"], dtype=object)
            fwd = build_pairs(res)
            del res
            q_df = s1.loc[q_ids].reset_index()
            tg = pd.read_parquet(V2 / "norm" / f"{split}_targets_{country}.parquet", columns=["gidx", "name_n", "name_k", "addr_n"])
            n_t = len(tg)
            fwd_trow = np.searchsorted(tg.gidx.values, fwd.t.values).astype(np.int32)
            edges = {"fwd": keyed(fwd.qi.values, fwd_trow)}
            attrs = {}
            print(f"{split} {country}: {len(q_ids):,} S1, {n_t:,} records, forward {len(fwd):,} pairs", flush=True)

            # 1c neural, both directions (first, so its large record matrix is freed before the lexical passes)
            ef, et = V2 / "emb" / f"{split}_{country}_s1.npy", V2 / "emb" / f"{split}_{country}_tg.npy"
            use_nn = ef.exists() and et.exists()
            if use_nn:
                ids = pd.read_parquet(V2 / "emb" / f"{split}_{country}_s1_ids.parquet").entity_id
                qpos_e = pd.Index(ids).get_indexer(q_ids)
                if (qpos_e < 0).any():
                    sys.exit(f"STOP: embeddings of {split} {country} do not cover every Source-1 query")
                Eq = torch.from_numpy(np.ascontiguousarray(np.load(ef, mmap_mode="r")[qpos_e]))
                Et = np.load(et, mmap_mode="r")   # sliced lazily by topk_search / pair_dot
                nn_cache = V2 / "cand" / f"nnedges_{split}_{country}.npz"   # a retry skips the slow neural search
            if use_nn and nn_cache.exists():
                c = np.load(nn_cache)
                edges["nn"] = c["kf"]
                attrs["nn_rank_q"] = (c["kf"], c["rf"], "min")
                if "kr" in c.files:
                    edges["nnr"] = c["kr"]
                    attrs["nn_rank_t"] = (c["kr"], c["rt"], "min")
                del c
                print(f"  neural: {len(edges['nn']):,} forward + {len(edges.get('nnr', [])):,} reverse pairs (cached)", flush=True)
            elif use_nn:
                _, i = topk_search(Eq, Et, args.nn_k)
                i = i.numpy()
                qq = np.repeat(np.arange(len(q_ids), dtype=np.int64), args.nn_k)
                rr = np.tile(np.arange(args.nn_k, dtype=np.int16), len(q_ids))
                ok = i.ravel() >= 0
                kf = keyed(qq[ok], i.ravel()[ok])
                edges["nn"] = kf
                attrs["nn_rank_q"] = (kf, rr[ok].astype(np.float32), "min")
                if args.nn_rev_k > 0:
                    _, i = topk_search(Et, Eq, args.nn_rev_k)
                    i = i.numpy()
                    tr = np.repeat(np.arange(n_t, dtype=np.int64), args.nn_rev_k)
                    rr = np.tile(np.arange(args.nn_rev_k, dtype=np.int16), n_t)
                    ok = i.ravel() >= 0
                    kr = keyed(i.ravel()[ok], tr[ok])
                    edges["nnr"] = kr
                    attrs["nn_rank_t"] = (kr, rr[ok].astype(np.float32), "min")
                np.savez(nn_cache, kf=attrs["nn_rank_q"][0], rf=attrs["nn_rank_q"][1],
                         **({"kr": attrs["nn_rank_t"][0], "rt": attrs["nn_rank_t"][1]} if "nn_rank_t" in attrs else {}))
                del Et, i, qq, rr
                gc.collect()
                print(f"  neural: {len(edges['nn']):,} forward + {len(edges.get('nnr', [])):,} reverse pairs  "
                      f"{time.time() - t0:.0f}s", flush=True)

            # lexical pass 1 over record blocks: 1b reverse edges and 1d second-hop running top-k
            vq = vectorize(pool, proj, q_df)
            xq = {v: view(vq, v) for v in rev_ks}
            if args.hop_anchors > 0:
                anc = fwd.rank_c.values < args.hop_anchors
                a_q, a_t = fwd.qi.values[anc], fwd_trow[anc]
                ua, inv = np.unique(a_t, return_inverse=True)
                va_c = torch.empty((len(ua), 512), dtype=torch.float16)   # filled in chunks: low peak RAM
                for a0 in range(0, len(ua), 200_000):
                    va_c[a0:a0 + 200_000] = view(vectorize(pool, proj, tg.iloc[ua[a0:a0 + 200_000]]), "c")[0]
                hs = hi = None
            rk = []
            for b0 in (range(0, n_t, BLOCK) if (rev_ks or args.hop_anchors > 0) else []):
                vb = vectorize(pool, proj, tg.iloc[b0:b0 + BLOCK])
                nb = len(tg.iloc[b0:b0 + BLOCK])
                for v, k in rev_ks.items():
                    xb, scale = view(vb, v)
                    _, i = topk_search(xb, xq[v][0], k, scale=scale)
                    del xb
                    i = i.numpy()
                    tr = np.repeat(np.arange(b0, b0 + nb, dtype=np.int64), k)
                    rank = np.tile(np.arange(k, dtype=np.int8), nb)
                    ok = i.ravel() >= 0
                    rk.append(pd.DataFrame({"key": keyed(i.ravel()[ok], tr[ok]), "r": rank[ok]}))
                if args.hop_anchors > 0:
                    cb, _ = view(vb, "c")
                    s, i = topk_search(va_c, cb, args.hop_k + 1, scale=0.5)
                    hs, hi = merge_topk(hs, hi, s, i, b0, args.hop_k + 1)
                    del cb
                del vb
                gc.collect()
                print(f"  records {min(b0 + BLOCK, n_t):,}/{n_t:,}  {time.time() - t0:.0f}s", flush=True)
            del xq
            if rk:
                r = pd.concat(rk).groupby("key").r.min()
                edges["rev"] = r.index.values
                attrs["rev_best"] = (r.index.values, r.values.astype(np.float32), "min")
                del rk, r
            print(f"  reverse: {len(edges.get('rev', [])):,} pairs", flush=True)
            if args.hop_anchors > 0:
                hs, hi = hs.float().numpy(), hi.numpy()
                hq = np.repeat(a_q, args.hop_k + 1)
                ht = hi[inv].ravel()
                hsc = hs[inv].ravel()
                ok = (ht >= 0) & (ht != np.repeat(a_t, args.hop_k + 1))
                h = pd.DataFrame({"key": keyed(hq[ok], ht[ok]), "s": hsc[ok]}).groupby("key").s.max()
                edges["hop"] = h.index.values
                attrs["hop_score"] = (h.index.values, h.values.astype(np.float32), "max")
                print(f"  second hop: {len(ua):,} anchors, {len(h):,} pairs", flush=True)
                del va_c, hs, hi, hq, ht, hsc, h

            # 1e name-only channel for records without an address
            if args.key_cap > 0:
                ke = []
                empty = np.flatnonzero(tg.addr_n.fillna("").values == "")
                te = tg.iloc[empty]
                for col in ("name_n", "name_k"):
                    qk = pd.DataFrame({"k": q_df[col].fillna("").values, "qi": np.arange(len(q_df))})
                    qk = qk[qk.k != ""]
                    cnt = qk.k.map(qk.k.value_counts())
                    qk = qk[cnt.values <= args.key_cap]
                    m = pd.DataFrame({"k": te[col].fillna("").values, "trow": empty}).merge(qk, on="k")
                    ke.append(keyed(m.qi.values, m.trow.values))
                edges["key"] = np.unique(np.concatenate(ke)) if ke else np.zeros(0, np.int64)
                print(f"  name-only keys: {len(edges['key']):,} pairs", flush=True)

            # union
            allk = np.unique(np.concatenate(list(edges.values())))
            u = pd.DataFrame({"qi": (allk >> 32).astype(np.int32), "trow": (allk & 0xFFFFFFFF).astype(np.int32)})
            for name, col in (("fwd", "f_fwd"), ("rev", "f_rev"), ("hop", "f_hop"), ("key", "f_key")):
                u[col] = np.isin(allk, edges[name]).astype(np.int8) if name in edges else np.int8(0)
            nn_keys = np.concatenate([edges[k] for k in ("nn", "nnr") if k in edges]) if use_nn else np.zeros(0, np.int64)
            u["f_nn"] = np.isin(allk, nn_keys).astype(np.int8)
            for col, (k_, v_, how) in attrs.items():
                arr = np.full(len(allk), 99.0 if how == "min" else np.nan, np.float32)
                (np.minimum if how == "min" else np.fmax).at(arr, np.searchsorted(allk, k_), v_)
                u[col] = arr
            for col in ("rev_best", "nn_rank_q", "nn_rank_t"):
                if col not in u:
                    u[col] = np.float32(99.0)
            if "hop_score" not in u:
                u["hop_score"] = np.float32(np.nan)
            fpos = np.searchsorted(allk, edges["fwd"])
            for c in RANKS:
                arr = np.full(len(allk), NOT_IN_VIEW, np.int8)
                arr[fpos] = fwd[c].values
                u[c] = arr
            fast = os.environ.get("BER_FAST_SIMS") == "1"   # reuse forward similarities (fast mode)
            if fast:
                sn0, sa0, sk0 = (np.full(len(allk), np.nan, np.float32) for _ in range(3))
                sn0[fpos], sa0[fpos], sk0[fpos] = fwd.sn.values, fwd.sa.values, fwd.sk.values
            nv = np.zeros(len(allk), np.int8)
            nv[fpos] = fwd.n_views.values
            u["n_views"] = nv
            del fwd, edges, attrs, nn_keys, fpos
            gc.collect()

            # lexical pass 2: similarity scores for every union pair, record block by record block
            qi, tr = u.qi.values, u.trow.values
            order = np.argsort(tr, kind="stable")
            bounds = np.searchsorted(tr[order], np.arange(0, n_t + BLOCK, BLOCK))
            sn, sa, sk = (np.zeros(len(u), np.float32) for _ in range(3))
            if fast:  # only pairs that the forward search did not score, and only their records
                sn, sa, sk = sn0, sa0, sk0
                need = np.flatnonzero(np.isnan(sn))
                ut, inv_t = np.unique(tr[need], return_inverse=True)
                for c0 in range(0, len(ut), BLOCK):
                    sel = (inv_t >= c0) & (inv_t < c0 + BLOCK)
                    rows, lt = need[sel], inv_t[sel] - c0
                    vb = vectorize(pool, proj, tg.iloc[ut[c0:c0 + BLOCK]])
                    sn[rows] = pair_dot(vq["name"], vb["name"], qi[rows], lt)
                    sa[rows] = pair_dot(vq["addr"], vb["addr"], qi[rows], lt)
                    sk[rows] = pair_dot(vq["skel"], vb["skel"], qi[rows], lt)
                    del vb
                del sn0, sa0, sk0
            for bi_, b0 in enumerate([] if fast else range(0, n_t, BLOCK)):
                rows = order[bounds[bi_]:bounds[bi_ + 1]]
                if not len(rows):
                    continue
                vb = vectorize(pool, proj, tg.iloc[b0:b0 + BLOCK])
                lt = tr[rows] - b0
                sn[rows] = pair_dot(vq["name"], vb["name"], qi[rows], lt)
                sa[rows] = pair_dot(vq["addr"], vb["addr"], qi[rows], lt)
                sk[rows] = pair_dot(vq["skel"], vb["skel"], qi[rows], lt)
                del vb
            u["sn"], u["sa"], u["sk"] = sn, sa, sk
            u["sc"] = ((sn + sa) / 2).astype(np.float32)
            u["sd"] = ((sk + sa) / 2).astype(np.float32)
            del vq, sn, sa, sk, order
            if use_nn:
                Et = np.load(et, mmap_mode="r")
                u["nn_score"] = pair_dot(Eq, Et, qi, tr)
                del Et, Eq
            else:
                u["nn_score"] = np.float32(np.nan)
            u["n_src"] = (u.f_fwd + u.f_rev + u.f_hop + u.f_nn + u.f_key).astype(np.int8)
            u["t"] = tg.gidx.values[tr].astype(np.int32)
            u = u.drop(columns="trow")
            u.to_parquet(dst.with_suffix(".tmp"), index=False)
            os.replace(dst.with_suffix(".tmp"), dst)
            pd.DataFrame({"entity_id": q_ids}).to_parquet(V2 / "cand" / f"union_{split}_{country}_qids.parquet", index=False)
            print(f"{split} {country}: union {len(u):,} pairs ({len(u) / len(q_ids):.1f} per S1; forward only "
                  f"{int(u.f_fwd.sum()) / len(q_ids):.1f})  {time.time() - t0:.0f}s", flush=True)
            if split == "train":
                tc = truth[truth.source1_entity_id.isin(set(q_ids))]
                qpos = pd.Series(np.arange(len(q_ids)), index=q_ids)
                tk = keyed(qpos.loc[tc.source1_entity_id].values, tid.gidx(tc.m.values).astype(np.int64))
                uk = u.qi.values.astype(np.int64) << 32 | u.t.values.astype(np.int64)
                srt = np.sort(uk)
                hit = srt[np.clip(np.searchsorted(srt, tk), 0, len(srt) - 1)] == tk
                fk = np.sort(uk[u.f_fwd.values == 1])
                fhit = fk[np.clip(np.searchsorted(fk, tk), 0, len(fk) - 1)] == tk
                recall[country] = {"true_pairs": int(len(tk)), "forward_found": int(fhit.sum()), "union_found": int(hit.sum()),
                                   "cand_per_s1_forward": float(len(fk) / len(q_ids)), "cand_per_s1_union": float(len(u) / len(q_ids))}
                json.dump(recall[country], open(RESULTS / f"recall_train_{country}.json", "w"), indent=2)
                print(f"  G1 recall ({len(tk):,} validation+holdout true pairs): forward {fhit.mean():.4f} -> union {hit.mean():.4f}",
                      flush=True)
            del u
            gc.collect()
            torch.cuda.empty_cache()
    if False and split == "train" and recall:  # aggregated by the parent process
        tot = {k: sum(r[k] for r in recall.values()) for k in ("true_pairs", "forward_found", "union_found")}
        recall["overall"] = {"forward_recall": tot["forward_found"] / tot["true_pairs"],
                             "union_recall": tot["union_found"] / tot["true_pairs"], **tot}
        json.dump(recall, open(RESULTS / "recall_train.json", "w"), indent=2)
        print(f"G1 candidate recall: forward {recall['overall']['forward_recall']:.4f} -> union "
              f"{recall['overall']['union_recall']:.4f} (target >= 0.995)", flush=True)
    print(f"candidates {split} done in {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
