"""Stage B: collective (sibling) features built from first-stage probabilities only (never from labels).

Records of one business across S2/S3 resemble each other. A weak candidate that closely agrees with the
entity's confident candidates ("anchors") is likely a match; one whose house number contradicts every
anchor is likely a decoy. Training rows must use out-of-fold first-stage probabilities.
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

ANCHOR_P = 0.5
MAX_ANCHORS = 6
SIB_FEATURES = ["p1", "p1_gap_q", "p1_rank_q", "p1_sum_q", "sib_n_anchor", "sib_n_anchor_s2", "sib_n_anchor_s3",
                "sib_cross_source", "sib_name_max", "sib_name_mean", "sib_addr_max", "sib_nosp_max", "sib_wmax",
                "sib_both_max", "sib_n_support", "sib_hn_agree", "sib_hn_conflict_all"]
SIB3_FEATURES = SIB_FEATURES + ["sib_lf_agree", "sib_lf_conflict_all"]


def sibling_features(df: pd.DataFrame, T: dict, lo: float = 0.01, hi: float = 0.99, extra: bool = False) -> pd.DataFrame:
    """df: rows with qkey, t, is_s3, p1 and trow (row index into target fields T).
    T: dict of arrays name/addr/nosp/hn (+ lf when extra) for targets. Pair-vs-anchor features only for
    lo < p1 < hi. extra=True adds legal-form agreement with the anchors (v3)."""
    cols = SIB3_FEATURES if extra else SIB_FEATURES
    out = pd.DataFrame(index=df.index)
    g = df.groupby("qkey", sort=False).p1
    out["p1"] = df.p1.astype(np.float32)
    out["p1_gap_q"] = (df.p1 - g.transform("max")).astype(np.float32)
    out["p1_rank_q"] = g.rank(ascending=False, method="first").astype(np.int16)
    out["p1_sum_q"] = g.transform("sum").astype(np.float32)

    anc = df[df.p1 >= ANCHOR_P][["qkey", "t", "p1", "is_s3", "trow"]]
    anc = anc[anc.groupby("qkey").p1.rank(ascending=False, method="first") <= MAX_ANCHORS]
    st = anc.groupby("qkey").agg(n=("p1", "size"), n3=("is_s3", "sum"))
    n = df.qkey.map(st.n).fillna(0)
    n3 = df.qkey.map(st.n3).fillna(0)
    out["sib_n_anchor"] = n.astype(np.int8)
    out["sib_n_anchor_s3"] = n3.astype(np.int8)
    out["sib_n_anchor_s2"] = (n - n3).astype(np.int8)
    out["sib_cross_source"] = ((n3 > 0) & (n - n3 > 0)).astype(np.int8)
    for c in cols[8:]:
        out[c] = np.float32(np.nan)

    unc = df[(df.p1 > lo) & (df.p1 < hi)][["qkey", "t", "trow"]].reset_index()
    m = unc.merge(anc.rename(columns={"t": "tj", "p1": "pj", "trow": "trow_j"})[["qkey", "tj", "pj", "trow_j"]], on="qkey")
    m = m[m.t != m.tj]
    if len(m):
        a, b = m.trow.values, m.trow_j.values
        name = cpdist(T["name"][a], T["name"][b], scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        nosp = cpdist(T["nosp"][a], T["nosp"][b], scorer=fuzz.ratio, workers=-1, dtype=np.float32)
        addr = cpdist(T["addr"][a], T["addr"][b], scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        addr[(T["addr"][a] == "") | (T["addr"][b] == "")] = np.nan
        ha, hb = T["hn"][a], T["hn"][b]
        both = (ha != "") & (hb != "")
        agree = np.where(both, (ha == hb).astype(np.float32), np.nan)
        conflict = np.where(both, (ha != hb).astype(np.float32), np.nan)
        agg = pd.DataFrame({
            "i": m["index"].values, "sib_name_max": name, "sib_name_mean": name, "sib_addr_max": addr,
            "sib_nosp_max": nosp, "sib_wmax": m.pj.values * np.maximum(name, nosp) / 100,
            "sib_both_max": np.minimum(name, np.nan_to_num(addr, nan=0.0)),
            "sib_n_support": ((name >= 90) | (np.nan_to_num(addr) >= 90)).astype(np.float32),
            "sib_hn_agree": agree, "sib_hn_conflict_all": conflict})
        how = {"sib_name_max": "max", "sib_name_mean": "mean", "sib_addr_max": "max", "sib_nosp_max": "max",
               "sib_wmax": "max", "sib_both_max": "max", "sib_n_support": "sum", "sib_hn_agree": "max",
               "sib_hn_conflict_all": "min"}
        if extra:
            la, lb = T["lf"][a], T["lf"][b]
            lboth = (la > 0) & (lb > 0)
            agg["sib_lf_agree"] = np.where(lboth, (la == lb).astype(np.float32), np.nan)
            agg["sib_lf_conflict_all"] = np.where(lboth, (la != lb).astype(np.float32), np.nan)
            how.update({"sib_lf_agree": "max", "sib_lf_conflict_all": "min"})
        r = agg.groupby("i").agg(how)
        out.loc[r.index, r.columns] = r.astype(np.float32).values
    return out[cols]
