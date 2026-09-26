"""Stage A: street/house-number agreement features.

Numbers come from the normalized address (leading zeros already stripped, punctuation split), so
"0323" == "323", "910-A" -> "910 a", "12/3" -> "12 3", "A-12" -> "a 12". Ordinals such as "2nd"/"4th"
(floor or street names) are kept in the number set but never chosen as the house number.
These are soft signals for the model, never hard rejection rules.
"""
import re

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cpdist

RE_NUM = re.compile(r"\d+")
RE_ORD = re.compile(r"^\d+(st|nd|rd|th)$")

NUM_FEATURES = ["hn_both", "hn_missing_q", "hn_missing_t", "hn_exact", "hn_prefix", "hn_suffix",
                "hn_len_q", "hn_len_t", "hn_len_diff", "hn_edit", "hn_q_in_t", "hn_t_in_q",
                "num_overlap", "num_jaccard", "num_cov_q", "num_cov_t", "num_prefix_any", "num_min_edit",
                "num_conflict"]


def parse_numbers(addr: str):
    """(house number, all numbers) of one normalized address; house number = first non-ordinal number."""
    nums, house = [], ""
    for tok in addr.split():
        found = RE_NUM.findall(tok)
        nums.extend(found)
        if not house and found and not RE_ORD.match(tok):
            house = found[0]
    return house, tuple(dict.fromkeys(nums))


def record_numbers(addr: pd.Series):
    """Vector of house numbers and tuple-of-numbers for a Series of normalized addresses."""
    parsed = [parse_numbers(a) for a in addr.fillna("").tolist()]
    return np.array([p[0] for p in parsed], dtype=object), np.array([p[1] for p in parsed], dtype=object)


def _pair_set_features(a: tuple, b: tuple):
    """Set-level features of two number tuples."""
    if not a or not b:
        return 0, np.nan, np.nan, np.nan, 0, np.nan, 0
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    pref = any(x != y and (x.startswith(y) or y.startswith(x)) for x in sa for y in sb)
    min_edit = min(Levenshtein.distance(x, y) for x in sa for y in sb)
    conflict = int(inter == 0 and not pref)
    return inter, inter / len(sa | sb), inter / len(sa), inter / len(sb), int(pref), min_edit, conflict


def number_features(hq: np.ndarray, nq: np.ndarray, ht: np.ndarray, nt: np.ndarray) -> pd.DataFrame:
    """Pairwise number features. hq/ht: house numbers (str, '' if none); nq/nt: tuples of all numbers."""
    bq, bt = hq != "", ht != ""
    both = bq & bt
    eq = both & (hq == ht)
    pre = both & ~eq & (np.char.startswith(hq.astype(str), ht.astype(str)) | np.char.startswith(ht.astype(str), hq.astype(str)))
    suf = both & ~eq & (np.char.endswith(hq.astype(str), ht.astype(str)) | np.char.endswith(ht.astype(str), hq.astype(str)))
    lq = np.char.str_len(hq.astype(str)).astype(np.int16)
    lt = np.char.str_len(ht.astype(str)).astype(np.int16)
    edit = cpdist(list(hq), list(ht), scorer=Levenshtein.distance, workers=-1).astype(np.float32)
    edit[~both] = np.nan
    q_in_t = np.array([h != "" and h in s for h, s in zip(hq, nt)], dtype=np.int8)
    t_in_q = np.array([h != "" and h in s for h, s in zip(ht, nq)], dtype=np.int8)
    sets = np.array([_pair_set_features(a, b) for a, b in zip(nq, nt)], dtype=np.float32)
    return pd.DataFrame({
        "hn_both": both.astype(np.int8), "hn_missing_q": (~bq).astype(np.int8), "hn_missing_t": (~bt).astype(np.int8),
        "hn_exact": eq.astype(np.int8), "hn_prefix": pre.astype(np.int8), "hn_suffix": suf.astype(np.int8),
        "hn_len_q": lq, "hn_len_t": lt, "hn_len_diff": np.where(both, np.abs(lq - lt), -1).astype(np.int16),
        "hn_edit": edit, "hn_q_in_t": q_in_t, "hn_t_in_q": t_in_q,
        "num_overlap": sets[:, 0], "num_jaccard": sets[:, 1], "num_cov_q": sets[:, 2], "num_cov_t": sets[:, 3],
        "num_prefix_any": sets[:, 4], "num_min_edit": sets[:, 5], "num_conflict": sets[:, 6],
    })
