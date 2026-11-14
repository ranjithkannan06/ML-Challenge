"""Phase: neural bi-encoder (layer 1c). Fine-tunes multilingual-e5 on the auxiliary ('ce') entities only, then embeds
every Source-1 entity and every S2/S3 record of both splits.

Writes {BER_ARTIFACTS}/models/biencoder/ and {BER_ARTIFACTS}/emb/{split}_{country}_{s1|tg}.npy (+ _s1_ids.parquet).
python src/neural.py --model intfloat/multilingual-e5-base --fit 300000 --val 40000 --hold 40000 --aux 150000
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.biencoder import batch_order, encode, record_text, train_biencoder  # noqa: E402
from ber.config import DATA, SPLITS, V2  # noqa: E402
from ber.featurize import TargetIds, target_table  # noqa: E402
from ber.pairs import build_pairs  # noqa: E402
from ber.sets import choose_sets  # noqa: E402
from features import labels_for  # noqa: E402

RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))


def training_pairs(sets: dict, max_pairs: int, log) -> tuple:
    """(anchor, positive, hard negative) texts from the auxiliary entities, ordered for in-batch safety."""
    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet", columns=["entity_id", "name_raw", "addr_n"]).set_index("entity_id")
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    tid = TargetIds("train")
    aux = sets["ce"]
    rows = []
    for f in sorted((V2 / "cand").glob("train_all_*.pt")):
        country = f.stem.split("_")[-1]
        res = torch.load(f)
        q_ids = np.array(res["q_ids"], dtype=object)
        p = build_pairs(res)
        del res
        qmask = pd.Index(q_ids).isin(aux)
        p = p[qmask[p.qi.values]]
        qpos = pd.Series(np.arange(len(q_ids)), index=q_ids)
        lab, _ = labels_for(q_ids, qmask, qpos, gt, tid, p.qi.values, p.t.values)
        tg = target_table("train", country)[["gidx", "name_raw", "addr_n"]]
        g = gt[gt.source1_entity_id.isin(set(q_ids[qmask]))]
        e = g.assign(m=g.matched_entity_ids.str.split(",")).explode("m")
        e = e[e.m.notna() & (e.m != "")]
        pos = pd.DataFrame({"qid": e.source1_entity_id.values, "t": tid.gidx(e.m.values)})
        pos = pos[pos.t.isin(pd.Index(tg.gidx.values))]
        neg = pd.DataFrame({"qid": q_ids[p.qi.values], "t": p.t.values, "sc": p.sc.values})[lab == 0]
        neg = neg.sort_values(["qid", "sc"], ascending=[True, False])
        neg["r"] = neg.groupby("qid").cumcount()
        pos["r"] = pos.groupby("qid").cumcount()
        ncount = neg.groupby("qid").size()
        pos["r"] = pos.r % pos.qid.map(ncount).fillna(1).astype(int).clip(lower=1)
        pos = pos.merge(neg[["qid", "r", "t"]].rename(columns={"t": "tn"}), on=["qid", "r"], how="left")
        tn = pos.tn.to_numpy(dtype=np.float64, na_value=np.nan)
        miss = np.isnan(tn)
        if miss.any():  # entities without a retrieved non-match get a random record of the same country
            tn[miss] = np.random.default_rng(0).choice(tg.gidx.values, int(miss.sum()))
        pos["tn"] = tn.astype(np.int64)
        tgi = tg.set_index("gidx")
        pos["a"] = record_text(s1.name_raw.reindex(pos.qid).fillna("").values, s1.addr_n.reindex(pos.qid).fillna("").values)
        pt, nt = tgi.loc[pos.t.values], tgi.loc[pos.tn.values]
        pos["b"] = record_text(pt.name_raw.values, pt.addr_n.fillna("").values)
        pos["c"] = record_text(nt.name_raw.values, nt.addr_n.fillna("").values)
        rows.append(pos[["qid", "a", "b", "c"]])
        log(f"{country}: {len(pos):,} training pairs from {pos.qid.nunique():,} auxiliary entities")
        del p, neg
    d = pd.concat(rows, ignore_index=True)
    if len(d) > max_pairs:
        keep = pd.Series(d.qid.unique()).sample(frac=1, random_state=0)
        cum = d.groupby("qid").size().reindex(keep).cumsum()
        d = d[d.qid.isin(set(cum.index[cum <= max_pairs]))].reset_index(drop=True)
    order = batch_order(d.qid.to_numpy(object), np.random.default_rng(0))
    d = d.iloc[order].reset_index(drop=True)
    return d.a.tolist(), d.b.tolist(), d.c.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--fit", type=int, default=300_000)
    ap.add_argument("--val", type=int, default=40_000)
    ap.add_argument("--hold", type=int, default=40_000)
    ap.add_argument("--aux", type=int, default=150_000)
    ap.add_argument("--pairs", type=int, default=500_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--enc-batch", type=int, default=512)
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    mdir = V2 / "models" / "biencoder"
    if not (mdir / "config.json").exists():
        ids = pd.read_parquet(V2 / "norm" / "train_source1.parquet", columns=["entity_id"]).entity_id
        sets = choose_sets(ids, SPLITS, args.fit, args.val, args.hold, args.aux)
        a, b, c = training_pairs(sets, args.pairs, log)
        log(f"bi-encoder training pairs: {len(a):,}; base model {args.model}")
        mdir.mkdir(parents=True, exist_ok=True)
        stats = train_biencoder(args.model, mdir, a, b, c, batch=args.batch, max_minutes=args.max_minutes, log=log)
        stats["base_model"] = args.model
        json.dump(stats, open(RESULTS / "biencoder_train.json", "w"), indent=2)
    edir = V2 / "emb"
    edir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        s1 = pd.read_parquet(V2 / "norm" / f"{split}_source1.parquet", columns=["entity_id", "country", "name_raw", "addr_n"])
        for f in sorted((V2 / "cand").glob(f"{split}_all_*.pt")):
            country = f.stem.split("_")[-1]
            sc = s1[s1.country == country]
            if not (edir / f"{split}_{country}_s1.npy").exists():
                pd.DataFrame({"entity_id": sc.entity_id.values}).to_parquet(edir / f"{split}_{country}_s1_ids.parquet", index=False)
                encode(mdir, record_text(sc.name_raw.values, sc.addr_n.fillna("").values), edir / f"{split}_{country}_s1.npy.tmp.npy",
                       batch=args.enc_batch, log=log)
                os.replace(edir / f"{split}_{country}_s1.npy.tmp.npy", edir / f"{split}_{country}_s1.npy")
            if not (edir / f"{split}_{country}_tg.npy").exists():
                tg = target_table(split, country)
                encode(mdir, record_text(tg.name_raw.values, tg.addr_n.fillna("").values), edir / f"{split}_{country}_tg.npy.tmp.npy",
                       batch=args.enc_batch, log=log)
                os.replace(edir / f"{split}_{country}_tg.npy.tmp.npy", edir / f"{split}_{country}_tg.npy")
            log(f"{split} {country}: embeddings ready ({time.time() - t0:.0f}s)")
    log(f"neural phase done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
