"""Cache the v3 feature tables of the stage2_001 split (100k fit / 24.6k val) for fast model experiments."""
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import V2  # noqa: E402
from ber.genfeat import GEN_FEATURES, RecordContext, gen_features  # noqa: E402
from ber.numfeat import NUM_FEATURES  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402

sys.path.insert(0, r"D:\ml\submission_v2\cloudwarrior_submission\code\business_entity_resolution\src\scripts")
import stage2_experiment as S  # noqa: E402

SCR = r"C:\Users\Ranjith\AppData\Local\Temp\claude\d--ml\e4ebe718-7ad4-4133-9b4f-7eed775b8177\scratchpad"
OUT = r"D:\ml\ber_work\lab\cache"
t0 = time.time()
fit, val = S.load_features()
s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet").merge(pd.read_parquet(f"{SCR}/extras_train_source1.parquet"),
                                                                  on="entity_id")
ext = pd.concat([pd.read_parquet(f"{SCR}/extras_train_source{k}.parquet") for k in (2, 3)], ignore_index=True)
s1i = s1.set_index("entity_id")
fit, _ = S.attach_records(fit, s1i)
val, _ = S.attach_records(val, s1i)
parts, Ts = {"fit": [], "val": []}, {}
for country in sorted(fit.country.unique()):
    s1c = s1[s1.country == country].reset_index(drop=True)
    tg = pd.read_parquet(V2 / "norm" / f"train_targets_{country}.parquet")
    tg["lf"] = ext.lf.values[tg.gidx.values]
    tg["nflag"] = ext.nflag.values[tg.gidx.values]
    ctx = RecordContext(s1c, tg, s1c)
    qpos = pd.Series(np.arange(len(s1c)), index=s1c.entity_id)
    for name, d in (("fit", fit), ("val", val)):
        dd = d[(d.country == country).values].reset_index(drop=True)
        trow = np.searchsorted(tg.gidx.values, dd.t.values)
        dd = pd.concat([dd, gen_features(qpos.loc[dd.qid].values, trow, ctx)], axis=1)
        dd["trow_c"], dd["cty"] = trow, country
        parts[name].append(dd)
    Ts[country] = ctx.T
    print(country, f"{time.time() - t0:.0f}s", flush=True)
fit = pd.concat(parts["fit"], ignore_index=True)
val = pd.concat(parts["val"], ignore_index=True)
for d in (fit, val):
    d["qkey"] = pd.factorize(d.qid)[0]
keep = FEATURES + NUM_FEATURES + GEN_FEATURES + ["qid", "t", "label", "n_true", "country", "cty", "trow_c", "qkey"]
fit[keep].to_parquet(f"{OUT}/fit.parquet", index=False)
val[keep].to_parquet(f"{OUT}/val.parquet", index=False)
pickle.dump(Ts, open(f"{OUT}/T.pkl", "wb"))
print("cached", len(fit), len(val), f"{time.time() - t0:.0f}s")
