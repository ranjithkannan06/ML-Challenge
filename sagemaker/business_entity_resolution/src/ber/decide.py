"""Decision rules turning pair probabilities into per-entity match sets, and the macro F0.5 metric."""
import numpy as np
import pandas as pd


def exclusive(df: pd.DataFrame, col="p") -> pd.DataFrame:
    """Keep each target only for the query where it has the highest probability."""
    best = df.groupby("t")[col].transform("max")
    return df[df[col] >= best]


def select_threshold(df: pd.DataFrame, thr: float, col="p") -> pd.DataFrame:
    """Keep pairs whose probability is at least `thr`."""
    return df[df[col] >= thr]


def select_expected_f(df: pd.DataFrame, col="p", floor=0.05) -> pd.DataFrame:
    """Per query choose top-k (k>=0) maximizing expected F0.5 under independent pair probabilities."""
    d = df[df[col] >= floor].sort_values(["qkey", col], ascending=[True, False])
    q = d.qkey.values
    p = d[col].values.astype(np.float64)
    start = np.r_[True, q[1:] != q[:-1]]
    gid = np.cumsum(start) - 1
    gstart = np.flatnonzero(start)
    k = np.arange(len(p)) - gstart[gid] + 1
    csum = np.cumsum(p)
    tp = csum - np.r_[0, csum][gstart][gid]
    total = np.add.reduceat(p, gstart)[gid]
    fn = total - tp
    fp = k - tp
    ef = 1.25 * tp / (1.25 * tp + 0.25 * fn + fp)
    # k = 0 scores 1 only when the entity truly has no match
    logq = np.log1p(-np.clip(p, 0, 1 - 1e-9))
    p_none = np.exp(np.add.reduceat(logq, gstart))
    gmax = np.maximum.reduceat(ef, gstart)
    kbest = pd.Series(np.where(ef >= gmax[gid], k, np.inf)).groupby(gid).transform("min").values
    keep = (k <= kbest) & (gmax[gid] > p_none[gid])
    return d[keep]


def macro_f05(pred: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """pred: rows (qid, tid) predicted. truth: rows (qid, n_true) for every evaluated entity plus
    true pairs in a 'pairs' frame attribute: truth.attrs['pairs'] with (qid, tid)."""
    tp = pred.merge(truth.attrs["pairs"], on=["qid", "tid"]).groupby("qid").size()
    npred = pred.groupby("qid").size()
    t = truth.set_index("qid").n_true
    npred = npred.reindex(t.index, fill_value=0)
    tp = tp.reindex(t.index, fill_value=0)
    prec = np.where(npred > 0, tp / npred.clip(lower=1), 1.0)
    rec = np.where(t > 0, tp / t.clip(lower=1), 1.0)
    f = np.where((prec + rec) > 0, 1.25 * prec * rec / (0.25 * prec + rec + 1e-12), 0.0)
    f = np.where((t == 0) & (npred == 0), 1.0, f)
    f = np.where((t == 0) & (npred > 0), 0.0, f)
    f = np.where((t > 0) & (npred == 0), 0.0, f)
    return {"f05": float(f.mean()), "precision": float(prec.mean()), "recall": float(rec.mean()),
            "singleton_acc": float(((t == 0) & (npred == 0)).sum() / max((t == 0).sum(), 1))}
