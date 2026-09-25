"""Stage-2 test inference: cached retrieval -> base + number features -> Stage-1 (2 fold models)
-> sibling features -> Stage-2 model -> fixed decision rule -> submission TSVs + run statistics.

python src/scripts/stage2_infer.py --tag all --out D:/ml/ber_work/output_stage2
Uses only test files and the saved stage2_test models; opening any ground-truth file aborts the run.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import xgboost as xgb

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from ber.config import DATA, V2  # noqa: E402
from ber.context import add_target_context_grouped, query_groups  # noqa: E402
from ber.decide import exclusive, select_expected_f, select_threshold  # noqa: E402
from ber.featurize import TargetIds, featurize, n_source2, target_table  # noqa: E402
from ber.numfeat import NUM_FEATURES, number_features, record_numbers  # noqa: E402
from ber.pairs import build_pairs  # noqa: E402
from ber.sibling import SIB_FEATURES, sibling_features  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402

REQUIRED = ["train/train_source1.tsv", "train/train_source2.tsv", "train/train_source3.tsv",
            "train/train_ground_truth.tsv", "test/test_source1.tsv", "test/test_source2.tsv", "test/test_source3.tsv"]
PROTECTED = [Path(r"D:\ml\coding\output"), SRC.parent / "output", V2.parent / "champion"]


def forbid_labels():
    """Abort if anything opens a ground-truth file during test inference."""
    def hook(event, args):
        if event == "open" and args and "ground_truth" in str(args[0]):
            raise RuntimeError(f"label leakage guard: attempted to open {args[0]}")
    sys.addaudithook(hook)


def check_dataset():
    """Print and verify the dataset root; stop on missing files or a corrupted train_source1."""
    print(f"Dataset root: {DATA}")
    missing = [r for r in REQUIRED if not (DATA / r).exists()]
    if missing:
        sys.exit(f"STOP: missing dataset files {missing}")
    with open(DATA / "train" / "train_source1.tsv", "rb") as f:
        f.seek(-(1 << 20), os.SEEK_END)
        if b"\x00" in f.read():
            sys.exit("STOP: train_source1.tsv contains NUL bytes (corrupted copy)")
    for r in REQUIRED:
        print(f"  ok  {r:32} {(DATA / r).stat().st_size:>12,} bytes")


class VramSampler(threading.Thread):
    """Samples device-wide GPU memory used (nvidia-smi) to report the peak."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.peak = max(self.peak, int(out.strip().splitlines()[0]))
            except Exception:
                pass
            time.sleep(2)


def load_models(model_dir: Path, device: str):
    """Load Stage-1 fold models + Stage-2 model and verify the feature schema against the code."""
    meta = json.load(open(model_dir / "stage2_bundle.json"))
    f1, f2 = FEATURES + NUM_FEATURES, FEATURES + NUM_FEATURES + SIB_FEATURES
    print(f"Base feature count: {len(FEATURES)}\n19 street-number features: {len(NUM_FEATURES)}\n"
          f"17 sibling features: {len(SIB_FEATURES)}\nTotal additional features: {len(NUM_FEATURES) + len(SIB_FEATURES)}\n"
          f"Final feature count: stage1 {len(f1)}, stage2 {len(f2)}")
    if len(NUM_FEATURES) != 19 or len(SIB_FEATURES) != 17 or meta["stage1_features"] != f1 or meta["stage2_features"] != f2:
        sys.exit("STOP: feature schema of code != saved bundle")
    boosters = []
    for name, feats in (("stage1_fold0", f1), ("stage1_fold1", f1), ("stage2", f2)):
        b = xgb.Booster()
        b.load_model(model_dir / f"{name}.json")
        b.set_param({"device": device})
        if list(b.feature_names) != feats:
            sys.exit(f"STOP: {name} feature names/order differ from code")
        boosters.append(b)
    iters = meta["stage1_best_iterations"] + [meta["stage2_best_iteration"]]
    return meta, f1, f2, boosters, iters


def main():
    """Run Stage-2 inference for all countries and write the two TSVs plus stats JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="all")
    ap.add_argument("--out", default=str(V2.parent.parent / "output_stage2"))
    ap.add_argument("--models", default=str(V2.parent / "experiments" / "stage2_test" / "models"))
    ap.add_argument("--xgb-device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--qchunk", type=int, default=100_000)
    ap.add_argument("--competition", default="matched", choices=["matched", "full"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    forbid_labels()
    t_start = time.time()
    out = Path(args.out).resolve()
    if any(out == p.resolve() for p in PROTECTED):
        sys.exit(f"STOP: {out} is a protected champion location")
    if (out / "matching_results.tsv").exists() and not args.overwrite:
        sys.exit(f"STOP: {out} already has outputs (use --overwrite only for a failed-run rerun)")
    out.mkdir(parents=True, exist_ok=True)
    check_dataset()
    vram = VramSampler()
    vram.start()
    meta, f1, f2, (b0, b1, b2), (i0, i1, i2) = load_models(Path(args.models), args.xgb_device)

    def pred(b, X, it):
        return b.predict(xgb.DMatrix(X), iteration_range=(0, it + 1))

    s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet").set_index("entity_id")
    n_s1_total = len(s1)
    tid = TargetIds("test")
    n_s2 = n_source2("test")
    files = sorted((V2 / "cand").glob(f"test_{args.tag}_*.pt"))
    if not files:
        sys.exit(f"STOP: no cached retrieval files test_{args.tag}_*.pt in {V2 / 'cand'}")
    n_queries = sum(len(torch.load(f)["q_ids"]) for f in files) if args.tag != "all" else n_s1_total
    d_train = meta["competition_density_train"]
    groups = max(1, round((n_queries / n_s1_total) / d_train)) if args.competition == "matched" else 1
    print(f"competition={args.competition}: {n_queries:,} queries of {n_s1_total:,} -> {groups} group(s) "
          f"(train density {d_train:.4f}, per-group test density {n_queries / n_s1_total / groups:.4f})", flush=True)

    tm = {"load_pairs": 0.0, "features": 0.0, "xgboost": 0.0, "decision": 0.0, "write": 0.0}
    stats = {"candidate_pairs": 0, "duplicate_candidate_pairs": 0, "inf_values": 0, "rows_scored": 0}
    nan_count = pd.Series(0, index=f2, dtype=np.int64)
    matches = {}
    seen = set()
    cand_f = open(out / "candidate_pairs.tsv", "w", encoding="utf-8", newline="\n")
    cand_f.write("source1_entity_id\tcandidate_entity_ids\n")
    for f in files:
        country = f.stem.split("_")[-1]
        t0 = time.time()
        res = torch.load(f)
        q_ids = np.array(res["q_ids"], dtype=object)
        p = build_pairs(res)
        del res
        p = add_target_context_grouped(p, query_groups(q_ids, groups))
        q_df = s1.loc[q_ids].reset_index()
        tg = target_table("test", country)
        hq, nq = record_numbers(q_df.addr_n)
        ht, nt = record_numbers(tg.addr_n)
        T = {"name": tg.name_n.to_numpy(object), "addr": tg.addr_n.to_numpy(object),
             "nosp": tg.name_n.str.replace(" ", "", regex=False).to_numpy(object), "hn": ht}
        tm["load_pairs"] += time.time() - t0
        scored = []
        for c0 in range(0, len(q_ids), args.qchunk):
            t1 = time.time()
            sub = p[(p.qi.values >= c0) & (p.qi.values < c0 + args.qchunk)]
            if not len(sub):
                continue
            fe = featurize(sub, q_df, tg, n_s2)
            stats["duplicate_candidate_pairs"] += int(fe.duplicated(["qi", "t"]).sum())
            trow = np.searchsorted(tg.gidx.values, fe.t.values)
            qi = fe.qi.values
            nf = number_features(hq[qi], nq[qi], ht[trow], nt[trow])
            X1 = pd.concat([fe[FEATURES].reset_index(drop=True), nf], axis=1)[f1]
            tm["features"] += time.time() - t1
            t1 = time.time()
            p1 = (pred(b0, X1, i0) + pred(b1, X1, i1)) / 2
            tm["xgboost"] += time.time() - t1
            t1 = time.time()
            sib = sibling_features(pd.DataFrame({"qkey": qi, "t": fe.t.values, "is_s3": fe.is_s3.values,
                                                 "p1": p1, "trow": trow}), T)
            X2 = pd.concat([X1, sib.reset_index(drop=True)], axis=1)[f2]
            tm["features"] += time.time() - t1
            num = X2.to_numpy(np.float32)
            stats["inf_values"] += int(np.isinf(num).sum())
            nan_count += pd.Series(np.isnan(num).sum(0), index=f2)
            del num
            t1 = time.time()
            p2 = pred(b2, X2, i2)
            tm["xgboost"] += time.time() - t1
            t1 = time.time()
            ids = tid.ids(fe.t.values.astype(np.int64))
            qid = q_ids[qi]
            g = pd.Series(ids).groupby(qid, sort=False).agg(",".join)
            cand_f.writelines(f"{q}\t{c}\n" for q, c in g.items())
            seen.update(g.index)
            tm["write"] += time.time() - t1
            scored.append(pd.DataFrame({"qkey": qi, "t": fe.t.values, "p": p2}))
            stats["rows_scored"] += len(fe)
            del fe, X1, X2, nf, sib
            print(f"  {country}: {min(c0 + args.qchunk, len(q_ids)):,}/{len(q_ids):,} queries  "
                  f"RAM {psutil.Process().memory_info().rss / 2**30:.1f} GiB  {time.time() - t0:.0f}s", flush=True)
        t1 = time.time()
        d = pd.concat(scored, ignore_index=True)
        pol = meta["policy"]
        if pol["excl"]:
            d = exclusive(d)
        sel = select_threshold(d, pol["param"]) if pol["rule"] == "thr" else select_expected_f(d, floor=pol["param"])
        sel = sel.assign(tid=tid.ids(sel.t.values.astype(np.int64)))
        for q, tl in sel.groupby(q_ids[sel.qkey.values], sort=False).tid.agg(",".join).items():
            matches[q] = tl
        tm["decision"] += time.time() - t1
        stats["candidate_pairs"] += len(d)
        print(f"{country}: {len(q_ids):,} queries, {len(d):,} candidate pairs, {len(sel):,} matches, "
              f"{time.time() - t0:.0f}s", flush=True)
        del p, d, scored, tg, T
        torch.cuda.empty_cache()

    all_ids = s1.index.tolist()
    cand_f.writelines(f"{q}\t\n" for q in all_ids if q not in seen)
    cand_f.close()
    with open(out / "matching_results.tsv", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("source1_entity_id\tmatched_entity_ids\n")
        fo.writelines(f"{q}\t{matches.get(q, '')}\n" for q in all_ids)
    vram.stop = True
    proc = psutil.Process().memory_info()
    stats.update({
        "tag": args.tag, "dataset_root": str(DATA), "artifacts": str(V2), "models": args.models,
        "xgb_device": args.xgb_device, "competition": args.competition, "competition_groups": groups,
        "queries": n_queries, "test_s1_total": n_s1_total, "entities_with_matches": len(matches),
        "timings_s": {k: round(v, 1) for k, v in tm.items()}, "total_runtime_s": round(time.time() - t_start),
        "peak_ram_gib": round(getattr(proc, "peak_wset", proc.rss) / 2**30, 2), "peak_vram_mib_device": vram.peak,
        "nan_rate": (nan_count / max(stats["rows_scored"], 1)).round(4).to_dict(), "policy": meta["policy"],
        "model_bundle": {k: meta[k] for k in ("source_experiment", "variant", "val_f05_reproduced",
                                              "stage1_best_iterations", "stage2_best_iteration")}})
    json.dump(stats, open(out / "run_stats.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "nan_rate"}, indent=2))


if __name__ == "__main__":
    main()
