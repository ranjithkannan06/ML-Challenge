"""Turn multi-view retrieval output into a deduplicated pair table with score/rank/context features."""
import numpy as np
import pandas as pd

NOT_IN_VIEW = 99


def _view_ranks(score):
    """Rank (0 = best) of each column within its row, by descending score."""
    order = np.argsort(-score, axis=1)
    rank = np.empty(order.shape, np.int8)
    np.put_along_axis(rank, order, np.arange(order.shape[1], dtype=np.int8)[None, :], axis=1)
    return rank


def build_pairs(res, chunk=100_000) -> pd.DataFrame:
    """Deduplicate (query, target) across views row by row (no global sort, low memory)."""
    views = list(res["views"])
    nq = res["views"][views[0]]["idx"].shape[0]
    vid = np.concatenate([np.full(res["views"][v]["idx"].shape[1], i, np.int8) for i, v in enumerate(views)])
    parts = []
    for c0 in range(0, nq, chunk):
        c1 = min(c0 + chunk, nq)
        T = np.concatenate([res["views"][v]["idx"][c0:c1].numpy() for v in views], 1)
        F = np.concatenate([res["views"][v]["feat"][c0:c1].numpy() for v in views], 1)
        R = np.concatenate([_view_ranks(res["views"][v]["score"][c0:c1].float().numpy()) for v in views], 1)
        o = np.argsort(T, axis=1, kind="stable")
        Ts = np.take_along_axis(T, o, 1)
        first = np.ones(Ts.shape, bool)
        first[:, 1:] = Ts[:, 1:] != Ts[:, :-1]
        uid = np.cumsum(first.ravel()) - 1
        n_u = int(uid[-1]) + 1
        ranks = np.full((n_u, len(views)), NOT_IN_VIEW, np.int8)
        ranks[uid, vid[o].ravel()] = np.take_along_axis(R, o, 1).ravel()
        keep = first.ravel()
        rows = np.broadcast_to(np.arange(c0, c1, dtype=np.int32)[:, None], T.shape).ravel()[keep]
        Fs = np.take_along_axis(F, o[..., None], 1).reshape(-1, 3)[keep]
        df = pd.DataFrame({"qi": rows, "t": Ts.ravel()[keep].astype(np.int32),
                           "sn": Fs[:, 0].astype(np.float32), "sa": Fs[:, 1].astype(np.float32),
                           "sk": Fs[:, 2].astype(np.float32)})
        for i, v in enumerate(views):
            df[f"rank_{v}"] = ranks[:, i]
        parts.append(df[df.t >= 0])
    out = pd.concat(parts, ignore_index=True)
    del parts
    out["n_views"] = (out[[f"rank_{v}" for v in views]] < NOT_IN_VIEW).sum(1).astype(np.int8)
    out["sc"] = ((out.sn + out.sa) / 2).astype(np.float32)
    out["sd"] = ((out.sk + out.sa) / 2).astype(np.float32)
    return out


def _margin_rank(t, s):
    """For each row: s minus best other score for the same target, rank of s within target, group size."""
    order = np.lexsort((-s, t))
    ts, ss = t[order], s[order]
    start = np.r_[True, ts[1:] != ts[:-1]]
    gid = np.cumsum(start) - 1
    gstart = np.flatnonzero(start)
    rank = np.arange(len(ts)) - gstart[gid]
    top1 = ss[gstart][gid]
    has2 = np.r_[gstart[1:], len(ts)] - gstart > 1
    top2 = np.where(has2, ss[np.minimum(gstart + 1, len(ts) - 1)], -1.0)[gid]
    margin = np.where(rank == 0, ss - top2, ss - top1)
    size = (np.r_[gstart[1:], len(ts)] - gstart)[gid]
    out_m, out_r, out_n = np.empty_like(margin), np.empty_like(rank), np.empty_like(size)
    out_m[order], out_r[order], out_n[order] = margin, rank, size
    return out_m.astype(np.float32), out_r.astype(np.int16), out_n.astype(np.int16)


def add_target_context(p: pd.DataFrame) -> pd.DataFrame:
    """Exclusivity features over ALL queries of a country (each S2/S3 record has at most one S1)."""
    t = p.t.values
    p["sc_margin_t"], p["rank_sc_t"], p["n_q_t"] = _margin_rank(t, p.sc.values)
    p["sd_margin_t"], _, _ = _margin_rank(t, p.sd.values)
    p["sn_margin_t"], _, _ = _margin_rank(t, p.sn.values)
    return p


def add_query_context(p: pd.DataFrame) -> pd.DataFrame:
    """Per-query context; p must contain every candidate of the queries it covers."""
    g = p.groupby("qi", sort=False)
    for c in ("sc", "sn", "sa", "sk", "sd"):
        p[f"{c}_gap_q"] = (p[c] - g[c].transform("max")).astype(np.float32)
    p["rank_sc_q"] = g.sc.rank(ascending=False, method="first").astype(np.int16)
    p["n_cand_q"] = g.sc.transform("size").astype(np.int16)
    p["n_strong_q"] = (p.sc > 0.75).groupby(p.qi).transform("sum").astype(np.int16)
    p["n_top_t_q"] = (p.rank_sc_t == 0).groupby(p.qi).transform("sum").astype(np.int16)
    return p
