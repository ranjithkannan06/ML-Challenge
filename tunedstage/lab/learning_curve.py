"""Learning curve for the Stage-2 recipe: same code/val/policy, fit on 25k / 50k / 100k entities (read-only)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(r"D:\ml\submission_v2\cloudwarrior_submission\code\business_entity_resolution\src")
sys.path.insert(0, str(SRC / "scripts"))
sys.path.insert(0, str(SRC))
import stage2_experiment as S  # noqa: E402
from ber.config import V2  # noqa: E402
from ber.numfeat import NUM_FEATURES  # noqa: E402
from ber.sibling import SIB_FEATURES, sibling_features  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402

fit_all, val = S.load_features()
s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet").set_index("entity_id")
fit_all, Tf = S.attach_records(fit_all, s1)
val, Tv = S.attach_records(val, s1)
val["qkey"] = pd.factorize(val.qid)[0]
truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
f1, f2 = FEATURES + NUM_FEATURES, FEATURES + NUM_FEATURES + SIB_FEATURES
u = fit_all.qid.unique()
rng = np.random.default_rng(3)
order = rng.permutation(len(u))
rows = []
for n in (25_000, 50_000, 100_000):
    t0 = time.time()
    keep = set(u[order[:n]])
    fit = fit_all[fit_all.qid.isin(keep)].reset_index(drop=True)
    fit["qkey"] = pd.factorize(fit.qid)[0]
    oof, pv, iters = S.oof_stage(fit, val, f1)
    fs = sibling_features(fit.assign(p1=oof), Tf)
    vs = sibling_features(val.assign(p1=pv), Tv)
    fit2 = pd.concat([fit[f1 + ["qid", "label"]], fs], axis=1)
    val2 = pd.concat([val[f1], vs], axis=1)
    m2 = S.train(fit2, f2)
    p2 = S.predict(m2, val2, f2)
    es = S.entity_scores(val, S.decide(val, p2, "expF", 0.2, False), truth_n)
    f05 = float(es.f.mean())
    rows.append((n, len(fit), round(f05, 5)))
    print(f"fit entities {n:>7,}  pairs {len(fit):>10,}  val macro F0.5 {f05:.5f}  ({time.time() - t0:.0f}s)", flush=True)
x = np.log2([r[0] for r in rows])
y = np.array([r[2] for r in rows])
a, b = np.polyfit(x, y, 1)
print(f"gain per doubling of training entities: {a:+.4f}")
for n in (200_000, 400_000, 800_000, 1_600_000):
    print(f"  log-linear extrapolation at {n:>9,}: {a * np.log2(n) + b:.4f}")
