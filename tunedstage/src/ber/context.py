"""Density-matched exclusivity (competition) features for inference.

Competition features (per S2/S3 record: margin to the best other Source-1 entity, rank among competing
Source-1 entities, number of competitors) depend on how many Source-1 entities were retrieved together.
A model trained on a retrieval sample with density d (share of Source-1 entities present) must see the same
density at inference, so test queries are split into ~1/d random disjoint groups and the features are
computed within each group. With one group this is identical to pairs.add_target_context.
"""
import hashlib

import numpy as np
import pandas as pd

from .pairs import _margin_rank


def query_groups(q_ids: np.ndarray, n_groups: int) -> np.ndarray:
    """Stable pseudo-random group per Source-1 id (md5-based, independent of order and machine)."""
    if n_groups <= 1:
        return np.zeros(len(q_ids), np.int16)
    return np.array([int(hashlib.md5(q.encode()).hexdigest()[:8], 16) % n_groups for q in q_ids], np.int16)


def add_target_context_grouped(p: pd.DataFrame, qgroup: np.ndarray) -> pd.DataFrame:
    """Same columns as pairs.add_target_context, computed separately inside each query group."""
    g = qgroup[p.qi.values]
    t = p.t.values
    cols = {"sc_margin_t": np.zeros(len(p), np.float32), "rank_sc_t": np.zeros(len(p), np.int16),
            "n_q_t": np.zeros(len(p), np.int16), "sd_margin_t": np.zeros(len(p), np.float32),
            "sn_margin_t": np.zeros(len(p), np.float32)}
    for k in np.unique(g):
        idx = np.flatnonzero(g == k)
        m, r, n = _margin_rank(t[idx], p.sc.values[idx])
        cols["sc_margin_t"][idx], cols["rank_sc_t"][idx], cols["n_q_t"][idx] = m, r, n
        cols["sd_margin_t"][idx] = _margin_rank(t[idx], p.sd.values[idx])[0]
        cols["sn_margin_t"][idx] = _margin_rank(t[idx], p.sn.values[idx])[0]
    for c, v in cols.items():
        p[c] = v
    return p
