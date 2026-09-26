"""Error laboratory for the v3 model (validation, decision thr 0.7 as selected): categorize ALL false negatives
(true pairs in candidates not selected) and false positives, with examples. Writes artifacts/reports/v3_errors.csv."""
import numpy as np
import pandas as pd

CACHE = r"D:\ml\ber_work\lab\cache"
SCR = r"C:\Users\Ranjith\AppData\Local\Temp\claude\d--ml\e4ebe718-7ad4-4133-9b4f-7eed775b8177\scratchpad"
val = pd.read_parquet(f"{CACHE}/val.parquet")
pred = pd.read_parquet(f"{SCR}/v3_val_pred.parquet")
assert (pred.qid.values == val.qid.values).all() and (pred.t.values == val.t.values).all()
val["p"] = pred.p2_v3.values
val["sel"] = val.p >= 0.7
fn = val[(val.label == 1) & ~val.sel].copy()
fp = val[(val.label == 0) & val.sel].copy()
# entity context: does the entity have other selected (correct) matches?
ok = val[(val.label == 1) & val.sel].groupby("qid").size()
for d in (fn, fp):
    d["entity_has_correct"] = d.qid.map(ok).fillna(0) > 0
    d["name_sim"], d["addr_sim"] = d.f_n_tset, d.f_a_tset
fn["cat"] = np.select(
    [fn.t_atok == 0, fn.t_script == 1, (fn.name_sim < 50) & (fn.addr_sim >= 80), fn.lf_conflict == 1,
     (fn.hn_both == 1) & (fn.hn_exact == 0), fn.name_sim < 85, fn.addr_sim < 70],
    ["empty_address", "native_script", "alias_name_same_address", "legal_form_conflict(true!)",
     "house_number_changed", "name_corruption", "address_corruption"], "similar_but_rejected")
fp["cat"] = np.select(
    [fp.lf_conflict == 1, (fp.hn_both == 1) & (fp.hn_exact == 0), fp.t_atok == 0,
     (fp.tok_q_un + fp.tok_t_un) >= 1, (fp.name_sim >= 95) & (fp.addr_sim >= 95)],
    ["legal_form_conflict", "house_number_differs", "empty_address", "word_differs", "near_identical(label noise?)"],
    "other")
for name, d in (("FALSE NEGATIVES (missed true pairs)", fn), ("FALSE POSITIVES (wrong pairs selected)", fp)):
    print(f"\n{name}: {len(d):,}")
    t = pd.DataFrame({"n": d.cat.value_counts(), "share": d.cat.value_counts(normalize=True).round(3),
                      "entity_has_other_correct": d.groupby("cat").entity_has_correct.mean().round(2),
                      "median_p": d.groupby("cat").p.median().round(3)})
    print(t.to_string())
pd.concat([fn.assign(kind="FN"), fp.assign(kind="FP")])[
    ["kind", "cat", "qid", "t", "p", "name_sim", "addr_sim", "entity_has_correct"]].to_csv(
    r"D:\ml\ber_work\artifacts\reports\v3_errors.csv", index=False)
