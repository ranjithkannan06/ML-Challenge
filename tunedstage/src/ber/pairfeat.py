"""One feature builder for training and test (train/serve parity): base 47 + number 19 + v3 26 features."""
import numpy as np
import pandas as pd

from .featurize import featurize
from .genfeat import GEN_FEATURES, RecordContext, gen_features
from .numfeat import NUM_FEATURES, number_features
from .strfeat import FEATURES

STAGE1_V0 = FEATURES + NUM_FEATURES
STAGE1_V1 = FEATURES + NUM_FEATURES + GEN_FEATURES


def pair_features(p: pd.DataFrame, q_df: pd.DataFrame, tg: pd.DataFrame, n_s2: int, ctx: RecordContext) -> pd.DataFrame:
    """p: candidate pairs (qi, t, retrieval scores, target context) covering every candidate of its queries."""
    fe = featurize(p, q_df, tg, n_s2)
    trow = np.searchsorted(tg.gidx.values, fe.t.values)
    qi = fe.qi.values
    nf = number_features(ctx.hq[qi], ctx.nq[qi], ctx.ht[trow], ctx.nt[trow])
    gf = gen_features(qi, trow, ctx)
    out = pd.concat([fe.reset_index(drop=True), nf, gf], axis=1)
    out["trow"] = trow.astype(np.int32)
    return out
