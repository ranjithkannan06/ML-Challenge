"""Phase: labelled pair features from the candidate UNION of the full train split (every Source-1 entity is present,
so exclusivity and competition features have the test-time density; context_drop removes 19% of entities so the
share of unclaimed records matches test).

Pass 1: per country, target + query context for every pair, stage-0 training rows (fit entities).
Stage 0: 2-fold out-of-fold XGBoost on retrieval/channel/context features -> p0 for every pair -> competition features.
Pass 2: per country, full pair features for the fit / val / hold entities and cross-encoder text pairs for 'ce'.
Entity sets come from ber.sets.choose_sets (shared with every other phase).
python src/features.py --fit 300000 --val 40000 --hold 40000 --ce 150000 --context-drop 0.19
Writes {BER_ARTIFACTS}/feat/{fit,val,hold,ce}_{country}.parquet and {BER_ARTIFACTS}/models/stage0/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.competition import S0_FEATURES, add_competition, fit_stage0, load_stage0, predict_all, prepare  # noqa: E402
from ber.config import DATA, SPLITS, V2  # noqa: E402
from ber.featurize import TargetIds, n_source2, target_table  # noqa: E402
from ber.genfeat import RecordContext  # noqa: E402
from ber.pairfeat import pair_features  # noqa: E402
from ber.pairs import add_target_context  # noqa: E402
from ber.sets import choose_sets  # noqa: E402


def labels_for(q_ids, qmask, qpos, gt, tid, qi, t):
    """Label pairs (qi, t) of the selected queries; also returns n_true per query id."""
    g = gt[gt.source1_entity_id.isin(set(q_ids[qmask]))]
    e = g.assign(m=g.matched_entity_ids.str.split(",")).explode("m")
    e = e[e.m.notna() & (e.m != "")]
    pos_key = (qpos.loc[e.source1_entity_id].values.astype(np.int64) << 32) + tid.gidx(e.m.values)
    key = (qi.astype(np.int64) << 32) + t.astype(np.int64)
    n_true = g.matched_entity_ids.map(lambda s: len([x for x in s.split(",") if x]))
    return np.isin(key, pos_key).astype(np.int8), pd.Series(n_true.values, index=g.source1_entity_id.values)


def union_files(split: str) -> list:
    return [f for f in sorted((V2 / "cand").glob(f"union_{split}_*.parquet")) if not f.stem.endswith("_qids")]


def union_qids(split: str, country: str) -> np.ndarray:
    return pd.read_parquet(V2 / "cand" / f"union_{split}_{country}_qids.parquet").entity_id.to_numpy(object)


def main():
    """Build context, stage 0 + competition, then fit/val/hold feature tables and cross-encoder pairs per country."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=int, default=300_000)
    ap.add_argument("--val", type=int, default=40_000)
    ap.add_argument("--hold", type=int, default=40_000, help="untouched holdout (never used to choose anything)")
    ap.add_argument("--ce", type=int, default=150_000)
    ap.add_argument("--ce-neg", type=int, default=8)
    ap.add_argument("--qchunk", type=int, default=50_000)
    ap.add_argument("--context-drop", type=float, default=0.0,
                    help="share of ALL train Source-1 entities left out of the exclusivity context (never fit/val/hold/ce)")
    args = ap.parse_args()
    out = V2 / "feat"
    out.mkdir(parents=True, exist_ok=True)
    files = union_files("train")
    if not files:
        sys.exit("STOP: no train candidate union (run candidates.py --split train first)")

    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet")
    ids = s1.entity_id
    chosen = choose_sets(ids, SPLITS, args.fit, args.val, args.hold, args.ce)
    print({k: len(v) for k, v in chosen.items()}, flush=True)
    protected = chosen["fit"] | chosen["val"] | chosen["hold"] | chosen["ce"]
    free = ids[~ids.isin(protected)]
    n_drop = min(int(round(args.context_drop * len(ids))), len(free))
    dropped = set(free.sample(n_drop, random_state=3)) if n_drop else set()
    (out / "context.json").write_text(json.dumps({"context_drop": args.context_drop, "dropped_entities": n_drop,
                                                  "density": 1 - n_drop / len(ids)}))
    print(f"exclusivity context: {n_drop:,} of {len(ids):,} Source-1 entities left out", flush=True)

    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    tid = TargetIds("train")
    n_s2 = n_source2("train")
    s1i = s1.set_index("entity_id")

    # ---- pass 1: context + stage-0 training rows
    for f in files:
        country = f.stem.split("_")[-1]
        ctxf = out / f"_ctx_{country}.parquet"
        if ctxf.exists():
            continue
        t0 = time.time()
        q_ids = union_qids("train", country)
        p = pd.read_parquet(f)
        if dropped:
            p = p[~pd.Index(q_ids).isin(dropped)[p.qi.values]].reset_index(drop=True)
        p = prepare(add_target_context(p), n_s2)
        fitmask = pd.Index(q_ids).isin(chosen["fit"])
        rows = fitmask[p.qi.values]
        qpos = pd.Series(np.arange(len(q_ids)), index=q_ids)
        lab, _ = labels_for(q_ids, fitmask, qpos, gt, tid, p.qi.values[rows], p.t.values[rows])
        s0l = np.full(len(p), -1, np.int8)
        s0l[rows] = lab
        p["s0_label"] = s0l
        p.to_parquet(ctxf.with_suffix(".tmp"), index=False)
        ctxf.with_suffix(".tmp").replace(ctxf)
        print(f"{country}: {len(q_ids):,} queries, {len(p):,} union pairs, context ready {time.time() - t0:.0f}s", flush=True)
        del p

    # ---- stage 0 (out-of-fold on fit entities)
    s0dir = V2 / "models" / "stage0"
    if not (s0dir / "bundle.json").exists():
        t0 = time.time()
        parts = []
        for f in files:
            country = f.stem.split("_")[-1]
            q_ids = union_qids("train", country)
            d = pd.read_parquet(out / f"_ctx_{country}.parquet", columns=S0_FEATURES + ["qi", "t", "s0_label"])
            d = d[d.s0_label >= 0].reset_index(drop=True)
            d["qid"] = q_ids[d.qi.values]
            d["label"] = d.s0_label.values
            d["country"] = country
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        del parts
        oof, _ = fit_stage0(d, s0dir)
        for country, g in d.assign(p0=oof).groupby("country"):
            g[["qi", "t", "p0"]].to_parquet(out / f"_s0oof_{country}.parquet", index=False)
        print(f"stage 0: {len(d):,} fit pairs, positives {int(d.label.sum()):,}, trained in {time.time() - t0:.0f}s", flush=True)
        del d
    models, iters = load_stage0(s0dir)

    # ---- pass 2: competition + full features per part
    for f in files:
        country = f.stem.split("_")[-1]
        if all((out / f"{part}_{country}.parquet").exists() for part in chosen):
            print("skip", country, flush=True)
            continue
        t0 = time.time()
        q_ids = union_qids("train", country)
        p = pd.read_parquet(out / f"_ctx_{country}.parquet").drop(columns="s0_label")
        p0 = predict_all(models, iters, p)
        oof = pd.read_parquet(out / f"_s0oof_{country}.parquet")
        key = p.qi.values.astype(np.int64) << 32 | p.t.values.astype(np.int64)
        ok = oof.qi.values.astype(np.int64) << 32 | oof.t.values.astype(np.int64)
        order = np.argsort(key)
        pos = order[np.searchsorted(key[order], ok)]
        p0[pos] = oof.p0.values  # fit rows: out-of-fold, never their own labels
        p = add_competition(p, p0)
        q_df = s1i.loc[q_ids].reset_index()
        tg = target_table("train", country)
        ctx = RecordContext(q_df, tg, s1[s1.country == country])
        qpos = pd.Series(np.arange(len(q_ids)), index=q_ids)
        print(f"{country}: competition features ready {time.time() - t0:.0f}s", flush=True)
        for part, ids_ in chosen.items():
            qmask = pd.Index(q_ids).isin(ids_)
            if not qmask.any():
                continue
            sub = p[qmask[p.qi.values]]
            if part == "ce":
                lab, n_true = labels_for(q_ids, qmask, qpos, gt, tid, sub.qi.values, sub.t.values)
                c = pd.DataFrame({"qi": sub.qi.values, "t": sub.t.values, "sc": sub.sc.values, "label": lab})
                neg_rank = c[c.label == 0].groupby("qi").sc.rank(ascending=False, method="first")
                keep = (c.label == 1) | (neg_rank.reindex(c.index).fillna(1e9) <= args.ce_neg)
                c = c[keep.values].reset_index(drop=True)
                c["qid"] = q_ids[c.qi.values]
                c["trow"] = np.searchsorted(tg.gidx.values, c.t.values).astype(np.int32)
                c.to_parquet(out / f"ce_{country}.parquet", index=False)
                print(f"{country} ce: {qmask.sum():,} queries, {len(c):,} text pairs, positives {int(c.label.sum()):,}",
                      flush=True)
                continue
            qsel = np.flatnonzero(qmask)
            chunks = []
            for c0 in range(0, len(qsel), args.qchunk):
                qs = qsel[c0:c0 + args.qchunk]
                m = np.zeros(len(q_ids), bool)
                m[qs] = True
                fe = pair_features(sub[m[sub.qi.values]], q_df, tg, n_s2, ctx)
                lab, _ = labels_for(q_ids, m, qpos, gt, tid, fe.qi.values, fe.t.values)
                fe["label"] = lab
                chunks.append(fe)
                print(f"  {country} {part}: {min(c0 + args.qchunk, len(qsel)):,}/{len(qsel):,} queries "
                      f"{time.time() - t0:.0f}s", flush=True)
            fe = pd.concat(chunks, ignore_index=True)
            del chunks
            _, n_true = labels_for(q_ids, qmask, qpos, gt, tid, fe.qi.values[:0], fe.t.values[:0])
            fe["qid"] = q_ids[fe.qi.values]
            fe["n_true"] = fe.qid.map(n_true).fillna(0).astype(np.int16).values
            fe.to_parquet(out / f"{part}_{country}.parquet", index=False)
            print(f"{country} {part}: {qmask.sum():,} queries, {len(fe):,} pairs, positives {int(fe.label.sum()):,}"
                  f" / true pairs {int(fe.drop_duplicates('qid').n_true.sum()):,}  {time.time() - t0:.0f}s", flush=True)
            del fe
        del p, tg, ctx


if __name__ == "__main__":
    main()
