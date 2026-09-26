"""Local proof: stage2_001 setup (100k fit / 24.6k val, same seeds) + v3 features. Read-only on artifacts."""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import V2  # noqa: E402  (A1000 ber is imported first and cached)
from ber.genfeat import GEN_FEATURES, RecordContext, gen_features  # noqa: E402
from ber.numfeat import NUM_FEATURES  # noqa: E402
from ber.sibling import SIB3_FEATURES, sibling_features  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402

sys.path.insert(0, r"D:\ml\submission_v2\cloudwarrior_submission\code\business_entity_resolution\src\scripts")
import stage2_experiment as S  # noqa: E402

SCR = r"C:\Users\Ranjith\AppData\Local\Temp\claude\d--ml\e4ebe718-7ad4-4133-9b4f-7eed775b8177\scratchpad"
t0 = time.time()
fit, val = S.load_features()
s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet")
ex1 = pd.read_parquet(f"{SCR}/extras_train_source1.parquet")
s1 = s1.merge(ex1, on="entity_id")
ext = pd.concat([pd.read_parquet(f"{SCR}/extras_train_source{k}.parquet") for k in (2, 3)], ignore_index=True)
s1i = s1.set_index("entity_id")
fit, _ = S.attach_records(fit, s1i)
val, _ = S.attach_records(val, s1i)
parts = {"fit": [], "val": []}
Ts = {}
for country in sorted(fit.country.unique()):
    s1c = s1[s1.country == country].reset_index(drop=True)
    tg = pd.read_parquet(V2 / "norm" / f"train_targets_{country}.parquet")
    tg["lf"] = ext.lf.values[tg.gidx.values]
    tg["nflag"] = ext.nflag.values[tg.gidx.values]
    ctx = RecordContext(s1c, tg, s1c)
    qpos = pd.Series(np.arange(len(s1c)), index=s1c.entity_id)
    for name, d in (("fit", fit), ("val", val)):
        m = (d.country == country).values
        dd = d[m].reset_index(drop=True)
        trow = np.searchsorted(tg.gidx.values, dd.t.values)
        g = gen_features(qpos.loc[dd.qid].values, trow, ctx)
        dd = pd.concat([dd, g], axis=1)
        dd["trow_c"] = trow
        dd["cty"] = country
        parts[name].append(dd)
    Ts[country] = ctx.T
    print(f"{country}: gen features done {time.time() - t0:.0f}s", flush=True)
fit = pd.concat(parts["fit"], ignore_index=True)
val = pd.concat(parts["val"], ignore_index=True)
del parts


def sib(d, p):
    """Sibling v3 features per country (T arrays are per country)."""
    outs = []
    for c, T in Ts.items():
        m = (d.cty == c).values
        x = d.loc[m, ["qkey", "t", "is_s3"]].assign(p1=p[m], trow=d.trow_c.values[m])
        outs.append(sibling_features(x, T, extra=True))
    return pd.concat(outs).loc[d.index]


for d in (fit, val):
    d["qkey"] = pd.factorize(d.qid)[0]
truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
country = val.drop_duplicates("qid").set_index("qid").country
f1 = FEATURES + NUM_FEATURES + GEN_FEATURES
print(f"features ready {time.time() - t0:.0f}s; stage-1 features {len(f1)}", flush=True)
oof, pv, iters = S.oof_stage(fit, val, f1)
r1, _ = S.evaluate(val, pv, truth_n, country)
print(f"v3 stage-1 only: F0.5 {r1['macro_f05']:.5f} ({r1['rule']} {r1['param']} excl={r1['excl']})", flush=True)
fs, vs = sib(fit, oof), sib(val, pv)
f2 = f1 + SIB3_FEATURES
fit2 = pd.concat([fit[f1 + ["qid", "label"]], fs], axis=1)
val2 = pd.concat([val[f1], vs], axis=1)
b2 = S.train(fit2, f2)
p2 = S.predict(b2, val2, f2)
r2, m2 = S.evaluate(val, p2, truth_n, country)
print(f"v3 stage-2: F0.5 {r2['macro_f05']:.5f} P {r2['precision']:.4f} R {r2['recall']:.4f} India {r2['f05_India']:.4f} "
      f"US {r2['f05_US']:.4f} wrong {r2['wrong_match_pairs']} missed {r2['missed_match_pairs']} "
      f"({r2['rule']} {r2['param']} excl={r2['excl']})  [baseline stage2_001: 0.96444, wrong 926, missed 5970]")
fixed = r2['rule'] == 'expF'
es = S.entity_scores(val, S.decide(val, p2, "expF", 0.2, False), truth_n)
print(f"v3 stage-2 with the SAME fixed policy (expF 0.2): {es.f.mean():.5f}")
imp = pd.Series(b2.get_score(importance_type="gain")).sort_values(ascending=False)
print("top gains:", ", ".join(f"{k}={v:.0f}" for k, v in imp.head(25).items()))
pd.DataFrame({"qid": val.qid, "t": val.t, "label": val.label, "p2_v3": p2}).to_parquet(f"{SCR}/v3_val_pred.parquet", index=False)
print(f"total {time.time() - t0:.0f}s")
