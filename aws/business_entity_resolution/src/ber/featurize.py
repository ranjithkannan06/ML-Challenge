"""Shared feature assembly for train and test."""
import numpy as np
import pandas as pd

from .config import V2
from .pairs import add_query_context
from .strfeat import record_fields, string_features


def n_source2(split: str) -> int:
    """Number of Source 2 rows; global target index >= this means Source 3."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(V2 / "norm" / f"{split}_source2.parquet").metadata.num_rows


def target_table(split: str, country: str) -> pd.DataFrame:
    """Normalized S2+S3 rows of one country with their global index `gidx`."""
    return pd.read_parquet(V2 / "norm" / f"{split}_targets_{country}.parquet")


def featurize(p: pd.DataFrame, q_df: pd.DataFrame, tg: pd.DataFrame, n_s2: int) -> pd.DataFrame:
    """p: pairs (qi, t=gidx, ...) with target context already added; q_df rows aligned with qi."""
    p = add_query_context(p.reset_index(drop=True))
    p["is_s3"] = (p.t >= n_s2).astype(np.int8)
    qsel = np.unique(p.qi.values)
    Q = record_fields(q_df.iloc[qsel].reset_index(drop=True))
    qrow = np.searchsorted(qsel, p.qi.values)
    tsel = np.unique(p.t.values)
    tloc = np.searchsorted(tg.gidx.values, tsel)
    T = record_fields(tg.iloc[tloc].reset_index(drop=True))
    trow = np.searchsorted(tsel, p.t.values)
    return string_features(p, Q, T, qrow, trow)


class TargetIds:
    """Map between global target index (row in S2 ++ S3) and entity id without big hash tables."""

    def __init__(self, split: str):
        """Build sorted numeric-id lookups for Source 2 and Source 3."""
        self.num, self.order, self.n2 = {}, {}, n_source2(split)
        for s in ("source2", "source3"):
            ids = pd.read_parquet(V2 / "norm" / f"{split}_{s}.parquet", columns=["entity_id"]).entity_id
            num = ids.str.slice(3).astype(np.int64).values
            o = np.argsort(num)
            self.num[s], self.order[s] = num[o], o

    def gidx(self, ids) -> np.ndarray:
        """Entity ids (S2-/S3-) -> global target index (-1 if unknown)."""
        ids = pd.Series(ids, dtype=str)
        out = np.full(len(ids), -1, np.int64)
        for s, pref, base in (("source2", "S2-", 0), ("source3", "S3-", self.n2)):
            m = ids.str.startswith(pref).values
            if m.any():
                n = ids[m].str.slice(3).astype(np.int64).values
                pos = np.clip(np.searchsorted(self.num[s], n), 0, len(self.num[s]) - 1)
                ok = self.num[s][pos] == n
                out[np.flatnonzero(m)[ok]] = self.order[s][pos[ok]] + base
        return out

    def ids(self, gidx: np.ndarray) -> np.ndarray:
        """Global target index -> entity id strings."""
        inv = {}
        for s in ("source2", "source3"):
            arr = np.empty(len(self.num[s]), np.int64)
            arr[self.order[s]] = self.num[s]
            inv[s] = arr
        out = np.empty(len(gidx), object)
        m2 = gidx < self.n2
        out[m2] = np.char.add("S2-", inv["source2"][gidx[m2]].astype(str))
        out[~m2] = np.char.add("S3-", inv["source3"][gidx[~m2] - self.n2].astype(str))
        return out
