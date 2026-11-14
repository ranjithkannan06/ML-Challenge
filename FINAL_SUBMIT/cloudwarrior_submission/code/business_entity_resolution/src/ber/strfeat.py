"""Record-level derived fields and vectorized pairwise string features (rapidfuzz, multithreaded)."""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist

RE_NUM = r"\b(\d+)\b"


def record_fields(df: pd.DataFrame) -> dict:
    """df has name_n, name_k, addr_n. Returns dict of numpy arrays (object for strings)."""
    nums = df.addr_n.str.findall(RE_NUM)
    first = nums.str[0].fillna("")
    return {
        "name": df.name_n.to_numpy(object),
        "skel": df.name_k.to_numpy(object),
        "nosp": df.name_n.str.replace(" ", "", regex=False).to_numpy(object),
        "addr": df.addr_n.to_numpy(object),
        "nums": nums.str.join(" ").to_numpy(object),
        "first": first.to_numpy(object),
        "ntok": df.name_n.str.count(" ").add(1).where(df.name_n.str.len() > 0, 0).to_numpy(np.int16),
        "atok": df.addr_n.str.count(" ").add(1).where(df.addr_n.str.len() > 0, 0).to_numpy(np.int16),
        "nnum": nums.str.len().to_numpy(np.int16),
    }


SCORERS = [
    ("f_n_ratio", "name", fuzz.ratio), ("f_n_tset", "name", fuzz.token_set_ratio),
    ("f_n_tsort", "name", fuzz.token_sort_ratio), ("f_n_partial", "name", fuzz.partial_ratio),
    ("f_n_jw", "name", JaroWinkler.normalized_similarity), ("f_n_nosp", "nosp", fuzz.ratio),
    ("f_k_ratio", "skel", fuzz.ratio), ("f_k_tset", "skel", fuzz.token_set_ratio),
    ("f_a_tset", "addr", fuzz.token_set_ratio), ("f_a_tsort", "addr", fuzz.token_sort_ratio),
    ("f_a_partial", "addr", fuzz.partial_ratio), ("f_num_tset", "nums", fuzz.token_set_ratio),
]


def string_features(p: pd.DataFrame, Q: dict, T: dict, qrow: np.ndarray, trow: np.ndarray,
                    chunk: int = 2_000_000) -> pd.DataFrame:
    """Adds pairwise string features to p. qrow/trow index into the record field arrays."""
    for name, field, scorer in SCORERS:
        out = np.empty(len(p), np.float32)
        for i in range(0, len(p), chunk):
            a = Q[field][qrow[i:i + chunk]]
            b = T[field][trow[i:i + chunk]]
            out[i:i + chunk] = cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32)
        p[name] = out
    qf, tf = Q["first"][qrow], T["first"][trow]
    p["num_first_eq"] = np.where((qf == "") | (tf == ""), -1, (qf == tf).astype(np.int8)).astype(np.int8)
    p["q_ntok"], p["t_ntok"] = Q["ntok"][qrow], T["ntok"][trow]
    p["q_atok"], p["t_atok"] = Q["atok"][qrow], T["atok"][trow]
    p["q_nnum"], p["t_nnum"] = Q["nnum"][qrow], T["nnum"][trow]
    p["name_exact"] = (Q["name"][qrow] == T["name"][trow]).astype(np.int8)
    p["skel_exact"] = (Q["skel"][qrow] == T["skel"][trow]).astype(np.int8)
    return p


FEATURES = [
    "sn", "sa", "sk", "sc", "sd", "rank_n", "rank_a", "rank_c", "rank_k", "rank_d", "n_views",
    "sc_margin_t", "rank_sc_t", "n_q_t", "sd_margin_t", "sn_margin_t",
    "sc_gap_q", "sn_gap_q", "sa_gap_q", "sk_gap_q", "sd_gap_q", "rank_sc_q", "n_cand_q", "n_strong_q",
    "n_top_t_q", "is_s3",
] + [s[0] for s in SCORERS] + [
    "num_first_eq", "q_ntok", "t_ntok", "q_atok", "t_atok", "q_nnum", "t_nnum", "name_exact", "skel_exact",
]
