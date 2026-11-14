"""v3 pair features aimed at the measured error patterns (all label-free, identical for train and test).

- legal form: reference vs candidate legal-form class (LLP vs Pvt Ltd decoys: 21% of wrong merges)
- name flags of the candidate (id suffix, domain, '#', brackets, caps, script, leet)
- name frequency: how many Source-1 / target records share the exact name or skeleton. Key for candidates with
  an EMPTY address (35% of missed matches): a unique name is strong evidence, a common one is not
- token difference: IDF-weighted tokens only on one side after fuzzy (typo) matching
  ("Hyderabad Travel" vs "Hyderabad Tobacco" at the same address)
"""
import math

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from .extras import FLAG_BITS
from .numfeat import record_numbers

LF_FEATURES = ["lf_q", "lf_t", "lf_eq", "lf_conflict", "lf_q_only", "lf_t_only"]
FLAG_FEATURES = [f"t_{k}" for k in FLAG_BITS] + ["q_nflag"]
COUNT_FEATURES = ["q_s1cnt", "t_s1cnt", "t_tgcnt", "t_s1skcnt"]
TOK_FEATURES = ["tok_q_un", "tok_t_un", "tok_q_idf_max", "tok_t_idf_max", "tok_q_idf_sum", "tok_t_idf_sum",
                "tok_com_idf_sum", "tok_wjacc", "tok_fuzzy"]
ADDR_TOK_FEATURES = ["atok_q_un", "atok_t_un", "atok_q_idf_max", "atok_t_idf_max", "atok_q_idf_sum", "atok_t_idf_sum",
                     "atok_com_idf_sum", "atok_wjacc", "atok_fuzzy"]
CONT_FEATURES = ["name_cont_q", "name_cont_t", "name_cont_min", "name_cont_max", "addr_cont_q", "addr_cont_t",
                 "addr_cont_min", "addr_cont_max", "name_len_ratio", "addr_len_ratio"]
MISS_FEATURES = ["q_name_missing", "t_name_missing", "q_addr_missing", "t_addr_missing", "both_addr_missing"]
GEN_FEATURES = LF_FEATURES + FLAG_FEATURES + COUNT_FEATURES + TOK_FEATURES
GEN4_FEATURES = GEN_FEATURES + ADDR_TOK_FEATURES + CONT_FEATURES + MISS_FEATURES


class RecordContext:
    """Per-country record arrays used by number features, v3 features and sibling features.

    q_df: Source-1 rows aligned with query index qi; tg: all target rows of the country (sorted by gidx);
    s1_country: all Source-1 rows of the country in this split (for name frequencies)."""

    def __init__(self, q_df: pd.DataFrame, tg: pd.DataFrame, s1_country: pd.DataFrame):
        self.hq, self.nq = record_numbers(q_df.addr_n)
        self.ht, self.nt = record_numbers(tg.addr_n)
        self.lf_q = q_df.lf.to_numpy(np.int8)
        self.lf_t = tg.lf.to_numpy(np.int8)
        self.fl_q = q_df.nflag.to_numpy(np.int16)
        self.fl_t = tg.nflag.to_numpy(np.int16)
        self.qname = q_df.name_n.fillna("").to_numpy(object)
        self.tname = tg.name_n.fillna("").to_numpy(object)
        vc_s1 = s1_country.name_n.value_counts()
        vc_s1k = s1_country.name_k.value_counts()
        vc_tg = tg.name_n.value_counts()

        def cnt(names, vc):
            c = names.map(vc).fillna(0).to_numpy(np.float32)
            c[(names.fillna("") == "").to_numpy()] = np.nan
            return c

        self.q_s1cnt = cnt(q_df.name_n, vc_s1)
        self.t_s1cnt = cnt(tg.name_n, vc_s1)
        self.t_tgcnt = cnt(tg.name_n, vc_tg)
        self.t_s1skcnt = cnt(tg.name_k, vc_s1k)
        tok = tg.name_n.fillna("").str.split().explode()
        df = tok[tok.notna() & (tok != "")].value_counts()
        n = max(len(tg), 1)
        self.idf = {k: float(math.log(n / (1.0 + v))) for k, v in df.items()}
        self.idf_max = float(math.log(n))
        self.qaddr = q_df.addr_n.fillna("").to_numpy(object)
        self.taddr = tg.addr_n.fillna("").to_numpy(object)
        atok = tg.addr_n.fillna("").str.split().explode()
        adf = atok[atok.notna() & (atok != "")].value_counts()
        self.aidf = {k: float(math.log(n / (1.0 + v))) for k, v in adf.items()}
        self.T = target_T(tg, self.ht)


def target_T(tg: pd.DataFrame, ht: np.ndarray = None) -> dict:
    """Target field arrays used by sibling features (rows aligned with tg)."""
    if ht is None:
        ht, _ = record_numbers(tg.addr_n)
    return {"name": tg.name_n.fillna("").to_numpy(object), "addr": tg.addr_n.fillna("").to_numpy(object),
            "nosp": tg.name_n.fillna("").str.replace(" ", "", regex=False).to_numpy(object),
            "hn": ht, "lf": tg.lf.to_numpy(np.int8)}


def _tok_diff(qn: str, tn: str, idf: dict, idf_max: float):
    """IDF-weighted one-sided tokens of two normalized names after fuzzy (typo) token matching."""
    if not qn or not tn:
        return (np.nan,) * 9
    Q, T = set(qn.split()), set(tn.split())
    com = Q & T
    qo, to = Q - com, T - com
    fuzzy = 0
    com_w = sum(idf.get(c, idf_max) for c in com)
    if qo and to:
        for a in sorted(qo):
            if len(a) < 3:
                continue
            best, bs = None, 0.0
            for b in to:
                if len(b) >= 3:
                    s = Levenshtein.normalized_similarity(a, b)
                    if s > bs:
                        best, bs = b, s
            if best is not None and (bs >= 0.7 or (min(len(a), len(best)) >= 3 and (a.startswith(best) or best.startswith(a)))):
                qo.discard(a)
                to.discard(best)
                fuzzy += 1
                com_w += idf.get(a, idf_max)
    qw = [idf.get(a, idf_max) for a in qo]
    tw = [idf.get(b, idf_max) for b in to]
    qs, ts = sum(qw), sum(tw)
    tot = com_w + qs + ts
    return (len(qo), len(to), max(qw, default=0.0), max(tw, default=0.0), qs, ts, com_w,
            com_w / tot if tot > 0 else np.nan, fuzzy)


def _cont(tok: np.ndarray, j0: int):
    """IDF-weighted directional containment from _tok_diff columns: common/(common+own-only) for q and t."""
    com, qo, to = tok[:, 6], tok[:, 4], tok[:, 5]
    with np.errstate(invalid="ignore", divide="ignore"):
        cq = com / (com + qo)
        ct = com / (com + to)
    return cq, ct


def gen_features(qi: np.ndarray, trow: np.ndarray, ctx: RecordContext, v4: bool = False) -> pd.DataFrame:
    """v3 features for pairs (query index qi, target row trow); v4 adds address/containment/missingness."""
    lq, lt = ctx.lf_q[qi], ctx.lf_t[trow]
    out = {"lf_q": lq, "lf_t": lt, "lf_eq": ((lq > 0) & (lq == lt)).astype(np.int8),
           "lf_conflict": ((lq > 0) & (lt > 0) & (lq != lt)).astype(np.int8),
           "lf_q_only": ((lq > 0) & (lt == 0)).astype(np.int8), "lf_t_only": ((lq == 0) & (lt > 0)).astype(np.int8)}
    ft = ctx.fl_t[trow]
    for k, bit in FLAG_BITS.items():
        out[f"t_{k}"] = ((ft & bit) > 0).astype(np.int8)
    out["q_nflag"] = ctx.fl_q[qi].astype(np.int16)
    out["q_s1cnt"], out["t_s1cnt"] = ctx.q_s1cnt[qi], ctx.t_s1cnt[trow]
    out["t_tgcnt"], out["t_s1skcnt"] = ctx.t_tgcnt[trow], ctx.t_s1skcnt[trow]
    qn, tn = ctx.qname[qi], ctx.tname[trow]
    idf, idf_max = ctx.idf, ctx.idf_max
    tok = np.array([_tok_diff(a, b, idf, idf_max) for a, b in zip(qn, tn)], dtype=np.float32).reshape(-1, 9)
    for j, c in enumerate(TOK_FEATURES):
        out[c] = tok[:, j]
    if not v4:
        return pd.DataFrame(out)[GEN_FEATURES]
    qa, ta = ctx.qaddr[qi], ctx.taddr[trow]
    aidf, amax = ctx.aidf, ctx.idf_max
    atok = np.array([_tok_diff(a, b, aidf, amax) for a, b in zip(qa, ta)], dtype=np.float32).reshape(-1, 9)
    for j, c in enumerate(ADDR_TOK_FEATURES):
        out[c] = atok[:, j]
    ncq, nct = _cont(tok, 0)
    acq, act = _cont(atok, 0)
    out.update({"name_cont_q": ncq, "name_cont_t": nct, "name_cont_min": np.fmin(ncq, nct), "name_cont_max": np.fmax(ncq, nct),
                "addr_cont_q": acq, "addr_cont_t": act, "addr_cont_min": np.fmin(acq, act), "addr_cont_max": np.fmax(acq, act)})
    lq = np.array([len(x) for x in qn], np.float32)
    lt = np.array([len(x) for x in tn], np.float32)
    laq = np.array([len(x) for x in qa], np.float32)
    lat = np.array([len(x) for x in ta], np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["name_len_ratio"] = np.fmin(lq, lt) / np.fmax(lq, lt)
        out["addr_len_ratio"] = np.fmin(laq, lat) / np.fmax(laq, lat)
    out.update({"q_name_missing": (lq == 0).astype(np.int8), "t_name_missing": (lt == 0).astype(np.int8),
                "q_addr_missing": (laq == 0).astype(np.int8), "t_addr_missing": (lat == 0).astype(np.int8),
                "both_addr_missing": ((laq == 0) & (lat == 0)).astype(np.int8)})
    return pd.DataFrame(out)[GEN4_FEATURES]
