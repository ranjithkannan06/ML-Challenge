"""GPU multi-view candidate retrieval.

Usage:
  python src/retrieve.py --split train --queries val --sample 30000   # quick recall study
  python src/retrieve.py --split train --queries all
  python src/retrieve.py --split test  --queries all
Writes {BER_ARTIFACTS}/cand/{split}_{tag}_{country}.pt
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import SPLITS, V2, WORKERS  # noqa: E402
COLS = ["country", "name_n", "name_k", "addr_n", "lf", "nflag", "name_raw"]


def split_targets_by_country(split):
    """Cache S2+S3 normalized rows per country with their global index (row in S2 ++ S3)."""
    import numpy as np
    import pandas as pd
    marker = V2 / "norm" / f"{split}_targets.done"
    if marker.exists():
        return
    tg = pd.concat([pd.read_parquet(V2 / "norm" / f"{split}_{s}.parquet", columns=COLS)
                    for s in ("source2", "source3")], ignore_index=True)
    tg["gidx"] = np.arange(len(tg), dtype=np.int64)
    for c, g in tg.groupby("country"):
        g.drop(columns="country").to_parquet(V2 / "norm" / f"{split}_targets_{c}.parquet", index=False)
    marker.write_text("ok")


def get_idf(pool, split):
    """Load or fit (on 1.5M target rows) the IDF weights for this split."""
    import numpy as np
    import pandas as pd
    from ber.vectors import SPECS, fit_idf
    f = V2 / f"idf_{split}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in SPECS}
    parts = [pd.read_parquet(p) for p in sorted((V2 / "norm").glob(f"{split}_targets_*.parquet"))]
    tg = pd.concat(parts, ignore_index=True)
    samp = tg.sample(min(1_500_000, len(tg)), random_state=0)
    del tg, parts
    idf = {k: fit_idf(pool, k, samp[col].tolist()) for k, (col, *_) in SPECS.items()}
    np.savez(f, **idf)
    return idf


def main():
    """Retrieve ~40 candidates per Source 1 entity with 5-view GPU search, per country."""
    import numpy as np
    import pandas as pd
    import torch
    from ber.search import MultiViewSearch
    from ber.vectors import Projector, vectorize

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--queries", default="val", choices=["val", "all"])
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--k", default="n=10,a=10,c=20,k=10,d=10")
    ap.add_argument("--block", type=int, default=1_000_000)
    ap.add_argument("--qbatch", type=int, default=400_000)
    ap.add_argument("--qchunk", type=int, default=2048)
    ap.add_argument("--tile", type=int, default=131072)
    ap.add_argument("--countries", default="", help="comma list to restrict (default: all)")
    args = ap.parse_args()
    ks = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.k.split(",")}
    tag = args.queries + (str(args.sample) if args.sample else "")
    out_dir = V2 / "cand"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_targets_by_country(args.split)
    s1 = pd.read_parquet(V2 / "norm" / f"{args.split}_source1.parquet")
    if args.queries == "val":
        val = set((SPLITS / "val_s1_ids.txt").read_text().split())
        s1 = s1[s1.entity_id.isin(val)]
    if args.sample:
        s1 = s1.sample(min(args.sample, len(s1)), random_state=0)
    if args.countries:
        s1 = s1[s1.country.isin(args.countries.split(","))]
    print(f"queries={len(s1):,}", flush=True)

    with Pool(WORKERS) as pool:
        proj = Projector(get_idf(pool, args.split))
        for country in sorted(s1.country.unique()):
            dst = out_dir / f"{args.split}_{tag}_{country}.pt"
            tfile = V2 / "norm" / f"{args.split}_targets_{country}.parquet"
            if dst.exists():
                print("skip", dst.name)
                continue
            q = s1[s1.country == country]
            if not tfile.exists():
                res = {"q_ids": q.entity_id.tolist(), "views": {
                    v: {"score": torch.full((len(q), k), -10.0, dtype=torch.float16),
                        "idx": torch.full((len(q), k), -1, dtype=torch.int64),
                        "feat": torch.zeros((len(q), k, 3), dtype=torch.float16)} for v, k in ks.items()}}
                torch.save(res, dst)
                print(f"{country}: no targets")
                continue
            t0 = time.time()
            tg = pd.read_parquet(tfile)
            gidx = torch.from_numpy(tg.gidx.values.copy())
            batches = []
            for b0 in range(0, len(q), args.qbatch):
                srch = MultiViewSearch(vectorize(pool, proj, q.iloc[b0:b0 + args.qbatch]), ks,
                                       qchunk=args.qchunk, tile=args.tile)
                for t_0 in range(0, len(tg), args.block):
                    tv = {k: v.cuda() for k, v in vectorize(pool, proj, tg.iloc[t_0:t_0 + args.block]).items()}
                    srch.add_block(tv, t_0)
                    del tv
                torch.cuda.synchronize()
                batches.append(srch.result_cpu())
                del srch
                torch.cuda.empty_cache()
                print(f"  {country}: queries {min(b0 + args.qbatch, len(q)):,}/{len(q):,} "
                      f"{time.time() - t0:.0f}s", flush=True)
            res = {"q_ids": q.entity_id.tolist(), "views": {}}
            for v in ks:
                s = torch.cat([b[v][0] for b in batches])
                i = torch.cat([b[v][1] for b in batches])
                f = torch.cat([b[v][2] for b in batches])
                gi = torch.where(i >= 0, gidx[i.clamp_min(0).long()], torch.full(i.shape, -1, dtype=torch.int64))
                res["views"][v] = {"score": s, "idx": gi, "feat": f}
            torch.save(res, dst)
            del tg, batches, res
            gc.collect()
            print(f"{country}: {len(q):,} queries done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
