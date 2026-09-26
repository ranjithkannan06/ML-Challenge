"""Compute (lf, nflag) for train S1/S2/S3 in file order (scratch, for the local v3 feature test)."""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.extras import extras_rows  # noqa: E402

DATA = r"D:\ml\data_orig\dataset\train"
OUT = r"C:\Users\Ranjith\AppData\Local\Temp\claude\d--ml\e4ebe718-7ad4-4133-9b4f-7eed775b8177\scratchpad"

if __name__ == "__main__":
    with Pool(8) as pool:
        for s in ("source1", "source2", "source3"):
            t0 = time.time()
            df = pd.read_csv(f"{DATA}/train_{s}.tsv", sep="\t", dtype=str, keep_default_na=False, usecols=["entity_id", "business_name"])
            names = df.business_name.tolist()
            chunks = [names[i:i + 50000] for i in range(0, len(names), 50000)]
            res = [r for part in pool.imap(extras_rows, chunks) for r in part]
            a = np.array(res, dtype=np.int16)
            pd.DataFrame({"entity_id": df.entity_id.values, "lf": a[:, 0].astype(np.int8), "nflag": a[:, 1]}).to_parquet(f"{OUT}/extras_train_{s}.parquet", index=False)
            print(s, len(df), f"{time.time() - t0:.0f}s", "lf>0 share", round(float((a[:, 0] > 0).mean()), 3), flush=True)
