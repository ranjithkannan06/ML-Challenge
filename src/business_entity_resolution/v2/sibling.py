"""Collective (sibling) features: similarity of each candidate to the query's confident matches.

Records of one business in S2/S3 resemble each other, so a weak candidate that closely matches a
confident sibling is likely a match too, and one that contradicts all confident siblings is not.
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

ANCHOR_P = 0.5
MAX_ANCHORS = 6
SIB_FEATURES = ["sib_n", "sib_psum", "sib_name_max", "sib_addr_max", "sib_nosp_max", "sib_wmax",
                "sib_both_max", "p1", "p1_gap_q", "p1_rank_q"]


def sibling_features(df: pd.DataFrame, T: dict, trow_of_t, lo=0.01, hi=0.99) -> pd.DataFrame:
    """df: rows with qkey, t, p1 (stage-1 prob). T: target record fields; trow_of_t maps t -> row in T."""
    df = df.copy()
    g = df.groupby("qkey", sort=False).p1
    df["p1_gap_q"] = (df.p1 - g.transform("max")).astype(np.float32)
    df["p1_rank_q"] = g.rank(ascending=False, method="first").astype(np.int16)
    anc = df[df.p1 >= ANCHOR_P][["qkey", "t", "p1"]]
    anc = anc[anc.groupby("qkey").p1.rank(ascending=False, method="first") <= MAX_ANCHORS]
    stats = anc.groupby("qkey").p1.agg(["size", "sum"])
    df["sib_n"] = df.qkey.map(stats["size"]).fillna(0).astype(np.int16)
    df["sib_psum"] = df.qkey.map(stats["sum"]).fillna(0).astype(np.float32)
    for c in SIB_FEATURES[2:7]:
        df[c] = np.float32(np.nan)

    unc = df[(df.p1 > lo) & (df.p1 < hi)][["qkey", "t"]].reset_index()
    m = unc.merge(anc.rename(columns={"t": "tj", "p1": "pj"}), on="qkey")
    m = m[m.t != m.tj]
    if len(m):
        a, b = trow_of_t(m.t.values), trow_of_t(m.tj.values)
        name = cpdist(T["name"][a], T["name"][b], scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        addr = cpdist(T["addr"][a], T["addr"][b], scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        nosp = cpdist(T["nosp"][a], T["nosp"][b], scorer=fuzz.ratio, workers=-1, dtype=np.float32)
        empty = (T["addr"][a] == "") | (T["addr"][b] == "")
        addr = np.where(empty, np.nan, addr).astype(np.float32)
        both = np.minimum(name, np.nan_to_num(addr, nan=0.0))
        agg = pd.DataFrame({"i": m["index"].values, "sib_name_max": name, "sib_addr_max": addr,
                            "sib_nosp_max": nosp, "sib_wmax": m.pj.values * np.maximum(name, nosp) / 100,
                            "sib_both_max": both}).groupby("i").max()
        df.loc[agg.index, agg.columns] = agg.values
    return df
