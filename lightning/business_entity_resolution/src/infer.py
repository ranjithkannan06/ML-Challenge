"""Phase 7: test inference for every trained variant in one pass (features computed once per chunk).

cached test retrieval -> pair features (base+number+v3) -> stage 1 -> [cross-encoder on uncertain pairs]
-> sibling features -> stage 2/3 -> decision rule chosen on validation -> TSVs per variant.
Writes <results>/output_<variant>/{matching_results.tsv,candidate_pairs.tsv} and <results>/infer_stats.json.
Opening any ground-truth file aborts the run (label-leakage guard).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import xgboost as xgb

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import V2  # noqa: E402
from ber.context import add_target_context_grouped, query_groups  # noqa: E402
from ber.competition import add_competition, load_stage0, predict_all, prepare  # noqa: E402
from ber.crossenc import band_mask, ce_features, load as load_ce, prefixed, record_texts, score  # noqa: E402
from ber.decide import exclusive, select_expected_f, select_threshold  # noqa: E402
from ber.featurize import TargetIds, n_source2, target_table  # noqa: E402
from ber.genfeat import RecordContext  # noqa: E402
from ber.pairfeat import pair_features  # noqa: E402
from ber.sibling import sibling_features  # noqa: E402

RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))


def forbid_labels():
    """Abort if anything opens a ground-truth file during test inference."""
    def hook(event, args):
        if event == "open" and args and "ground_truth" in str(args[0]):
            raise RuntimeError(f"label leakage guard: attempted to open {args[0]}")
    sys.addaudithook(hook)


class Variant:
    """Saved models + schema + decision rule of one variant."""

    def __init__(self, path: Path):
        self.meta = json.load(open(path / "bundle.json"))
        self.name = self.meta["variant"]
        self.f1, self.f2 = self.meta["stage1_features"], self.meta["stage2_features"]
        self.folds, self.stage2 = [], xgb.Booster()
        for k in range(2):
            b = xgb.Booster()
            b.load_model(path / f"stage1_fold{k}.json")
            b.set_param({"device": "cuda"})
            if list(b.feature_names) != self.f1:
                sys.exit(f"STOP: {self.name} stage-1 feature schema mismatch")
            self.folds.append(b)
        self.stage2.load_model(path / "stage2.json")
        self.stage2.set_param({"device": "cuda"})
        if list(self.stage2.feature_names) != self.f2:
            sys.exit(f"STOP: {self.name} stage-2 feature schema mismatch")
        self.it1 = self.meta["stage1_best_iterations"]
        self.it2 = self.meta["stage2_best_iteration"]
        self.ce = self.meta.get("ce")

    def p1(self, X: pd.DataFrame) -> np.ndarray:
        d = xgb.DMatrix(X[self.f1])
        return np.mean([b.predict(d, iteration_range=(0, it + 1)) for b, it in zip(self.folds, self.it1)], axis=0)

    def p2(self, X: pd.DataFrame) -> np.ndarray:
        return self.stage2.predict(xgb.DMatrix(X[self.f2]), iteration_range=(0, self.it2 + 1))


def main():
    """Score all test candidates with every available variant and write one submission per variant."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--qchunk", type=int, default=50_000)
    ap.add_argument("--variants", default="V0,V1,V2")
    args = ap.parse_args()
    forbid_labels()
    t_start = time.time()
    variants = [Variant(V2 / "models" / v) for v in args.variants.split(",") if (V2 / "models" / v / "bundle.json").exists()]
    if not variants:
        sys.exit("STOP: no trained variants found")
    print("variants:", [v.name for v in variants], flush=True)
    ce_var = next((v for v in variants if v.ce), None)
    s1_var = {v.name: v for v in variants}
    ce_models = []
    if ce_var:
        for m in ce_var.ce["models"]:
            tok, mdl = load_ce(m["dir"])
            ce_models.append((m["prefix"], tok, mdl))
    s0_models, s0_iters = load_stage0(V2 / "models" / "stage0")
    p1_source = {"V2": "V1"} if "V1" in s1_var else {}

    s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet")
    s1i = s1.set_index("entity_id")
    n_s1_total = len(s1)
    tid = TargetIds("test")
    n_s2 = n_source2("test")
    files = [f for f in sorted((V2 / "cand").glob("union_test_*.parquet")) if not f.stem.endswith("_qids")]
    only = os.environ.get("BER_INFER_ONLY", "")  # helper mode: score only these countries (probabilities only)
    if only:
        files = [f for f in files if f.stem.split("_")[-1] in only.split(",")]
    if not files:
        sys.exit("STOP: no test candidate union (run candidates.py --split test)")
    d_train = variants[0].meta["competition_density_train"]
    groups = max(1, round(1.0 / d_train))
    print(f"competition groups: {groups} (train density {d_train:.4f})", flush=True)

    tm = {"load": 0.0, "features": 0.0, "xgboost": 0.0, "cross_encoder": 0.0, "decision": 0.0, "write": 0.0}
    stats = {"candidate_pairs": 0, "inf_values": 0, "ce_pairs": 0}
    matches = {v.name: {} for v in variants}
    seen = set()
    cand_dir = RESULTS / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    probs_dir = V2 / "probs"
    probs_dir.mkdir(parents=True, exist_ok=True)
    cand_f = open(cand_dir / "candidate_pairs.tsv", "w", encoding="utf-8", newline="\n")
    cand_f.write("source1_entity_id\tcandidate_entity_ids\n")
    for f in files:
        country = f.stem.split("_")[-1]
        t0 = time.time()
        q_ids = pd.read_parquet(V2 / "cand" / f"union_test_{country}_qids.parquet").entity_id.to_numpy(object)
        p = pd.read_parquet(f)
        if all((probs_dir / f"{v.name}_{country}.parquet").exists() for v in variants):
            # resume: this country was scored before a crash -> candidates + decisions from saved probabilities
            for c0 in range(0, len(q_ids), args.qchunk):
                sub = p[(p.qi.values >= c0) & (p.qi.values < c0 + args.qchunk)]
                g = pd.Series(tid.ids(sub.t.values.astype(np.int64))).groupby(q_ids[sub.qi.values], sort=False).agg(",".join)
                cand_f.writelines(f"{q}\t{c}\n" for q, c in g.items())
                seen.update(g.index)
                stats["candidate_pairs"] += len(sub)
            for v in variants:
                d = pd.read_parquet(probs_dir / f"{v.name}_{country}.parquet")
                d["qkey"] = pd.factorize(d.qid)[0]
                pol = v.meta["policy"]
                if pol["excl"]:
                    d = exclusive(d)
                sel = select_threshold(d, pol["param"]) if pol["rule"] == "thr" else select_expected_f(d, floor=pol["param"])
                sel = sel.assign(tid=tid.ids(sel.t.values.astype(np.int64)))
                for q, tl in sel.groupby("qid", sort=False).tid.agg(",".join).items():
                    matches[v.name][q] = tl
                print(f"{country} {v.name}: {len(sel):,} matches (resumed from saved probabilities)", flush=True)
            del p
            continue
        p = prepare(add_target_context_grouped(p, query_groups(q_ids, groups)), n_s2)
        p = add_competition(p, predict_all(s0_models, s0_iters, p))  # layer 2b over every test entity
        q_df = s1i.loc[q_ids].reset_index()
        tg = target_table("test", country)
        ctx = RecordContext(q_df, tg, s1[s1.country == country])
        tm["load"] += time.time() - t0
        scored = {v.name: [] for v in variants}
        for c0 in range(0, len(q_ids), args.qchunk):
            t1 = time.time()
            sub = p[(p.qi.values >= c0) & (p.qi.values < c0 + args.qchunk)]
            if not len(sub):
                continue
            fe = pair_features(sub, q_df, tg, n_s2, ctx)
            qi, trow = fe.qi.values, fe.trow.values
            base = pd.DataFrame({"qkey": qi, "t": fe.t.values, "is_s3": fe.is_s3.values, "trow": trow})
            tm["features"] += time.time() - t1
            p1s = {}
            for v in variants:
                src = p1_source.get(v.name, v.name)
                if src not in p1s:
                    t1 = time.time()
                    p1s[src] = s1_var[src].p1(fe) if src in s1_var else v.p1(fe)
                    tm["xgboost"] += time.time() - t1
            for v in variants:
                t1 = time.time()
                p1 = p1s[p1_source.get(v.name, v.name)]
                sib = sibling_features(base.assign(p1=p1), ctx.T, extra=v.meta["sib_extra"])
                X = pd.concat([fe, sib.reset_index(drop=True)], axis=1)
                tm["features"] += time.time() - t1
                if v.ce:
                    t1 = time.time()
                    band = band_mask(qi, p1, v.ce["lo"], v.ce["hi"], v.ce.get("top_k", 0))
                    qr, tr = q_df.iloc[qi[band]], tg.iloc[trow[band]]
                    a_txt = record_texts(qr.name_raw.values, qr.addr_n.fillna("").values)
                    b_txt = record_texts(tr.name_raw.values, tr.addr_n.fillna("").values)
                    for prefix, tok, mdl in ce_models:
                        X = pd.concat([X, prefixed(ce_features(qi, band, score(mdl, tok, a_txt, b_txt)), prefix)], axis=1)
                    torch.cuda.empty_cache()  # PyTorch's cache would otherwise starve XGBoost of GPU memory
                    stats["ce_pairs"] += int(band.sum()) * len(ce_models)
                    tm["cross_encoder"] += time.time() - t1
                t1 = time.time()
                stats["inf_values"] += int(np.isinf(X[v.f2].to_numpy(np.float32)).sum())
                pv = v.p2(X)
                tm["xgboost"] += time.time() - t1
                scored[v.name].append(pd.DataFrame({"qkey": qi, "t": fe.t.values, "p": pv}))
            t1 = time.time()
            ids = tid.ids(fe.t.values.astype(np.int64))
            g = pd.Series(ids).groupby(q_ids[qi], sort=False).agg(",".join)
            cand_f.writelines(f"{q}\t{c}\n" for q, c in g.items())
            seen.update(g.index)
            stats["candidate_pairs"] += len(fe)
            tm["write"] += time.time() - t1
            del fe, X, base
            print(f"  {country}: {min(c0 + args.qchunk, len(q_ids)):,}/{len(q_ids):,} queries  "
                  f"RAM {psutil.Process().memory_info().rss / 2**30:.1f} GiB  {time.time() - t0:.0f}s", flush=True)
        t1 = time.time()
        for v in variants:
            d = pd.concat(scored[v.name], ignore_index=True)
            keep = d.p.values >= 1e-3  # saved so a new decision rule never needs re-inference (redecide.py)
            pd.DataFrame({"qid": q_ids[d.qkey.values[keep]], "t": d.t.values[keep].astype(np.int32),
                          "p": d.p.values[keep].astype(np.float32)}).to_parquet(probs_dir / f"{v.name}_{country}.tmp",
                                                                                  index=False)
            os.replace(probs_dir / f"{v.name}_{country}.tmp", probs_dir / f"{v.name}_{country}.parquet")
            pol = v.meta["policy"]
            if pol["excl"]:
                d = exclusive(d)
            sel = select_threshold(d, pol["param"]) if pol["rule"] == "thr" else select_expected_f(d, floor=pol["param"])
            sel = sel.assign(tid=tid.ids(sel.t.values.astype(np.int64)))
            for q, tl in sel.groupby(q_ids[sel.qkey.values], sort=False).tid.agg(",".join).items():
                matches[v.name][q] = tl
            print(f"{country} {v.name}: {len(sel):,} matches", flush=True)
        tm["decision"] += time.time() - t1
        del p, scored, tg, ctx
        torch.cuda.empty_cache()

    if only:  # helper: the probabilities are saved; the main run turns them into the outputs
        cand_f.close()
        print(f"helper done: {only}", flush=True)
        return
    all_ids = s1.entity_id.tolist()
    cand_f.writelines(f"{q}\t\n" for q in all_ids if q not in seen)
    cand_f.close()
    for v in variants:
        out = RESULTS / f"output_{v.name}"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "matching_results.tsv", "w", encoding="utf-8", newline="\n") as fo:
            fo.write("source1_entity_id\tmatched_entity_ids\n")
            fo.writelines(f"{q}\t{matches[v.name].get(q, '')}\n" for q in all_ids)
        dst = out / "candidate_pairs.tsv"
        if dst.exists():
            dst.unlink()
        try:
            os.link(cand_dir / "candidate_pairs.tsv", dst)
        except OSError:
            import shutil
            shutil.copy(cand_dir / "candidate_pairs.tsv", dst)
    proc = psutil.Process().memory_info()
    stats.update({"variants": [v.name for v in variants], "competition_groups": groups,
                  "entities_with_matches": {k: len(v) for k, v in matches.items()},
                  "timings_s": {k: round(v, 1) for k, v in tm.items()}, "total_runtime_s": round(time.time() - t_start),
                  "peak_ram_gib": round(getattr(proc, "peak_wset", proc.rss) / 2**30, 2)})
    json.dump(stats, open(RESULTS / "infer_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
