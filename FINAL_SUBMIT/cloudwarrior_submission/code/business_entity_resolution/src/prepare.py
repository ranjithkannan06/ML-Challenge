"""Phase 1: normalize all six source files once, with v3 record extras -> {BER_ARTIFACTS}/norm/*.parquet.

Columns: entity_id, country, name_n, name_k, addr_n (normalized), lf (legal form), nflag (name flags),
name_raw (original name, used by the cross-encoder).
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import DATA, V2, WORKERS  # noqa: E402
from ber.extras import extras_rows  # noqa: E402
from ber.text import normalize_rows  # noqa: E402

OUT = V2 / "norm"
CHUNK = 50_000


def work(rows):
    """Worker: (name, address) rows -> normalized fields + extras."""
    return normalize_rows(rows), extras_rows([r[0] for r in rows])


def run(split: str, src: str, pool: Pool):
    """Normalize one source file and save it as parquet."""
    dst = OUT / f"{split}_{src}.parquet"
    if dst.exists():
        print("skip", dst.name, flush=True)
        return
    t0 = time.time()
    df = pd.read_csv(DATA / split / f"{split}_{src}.tsv", sep="\t", dtype=str, keep_default_na=False,
                     na_values=[""])
    rows = list(zip(df.business_name.tolist(), df.business_address.tolist()))
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    norm, ext = [], []
    for n, e in pool.imap(work, chunks):
        norm.extend(n)
        ext.extend(e)
    out = pd.DataFrame(norm, columns=["name_n", "name_k", "addr_n"])
    out.insert(0, "entity_id", df.entity_id.values)
    out.insert(1, "country", df.country.fillna("UNK").values)
    e = np.array(ext, dtype=np.int16).reshape(-1, 2)
    out["lf"] = e[:, 0].astype(np.int8)
    out["nflag"] = e[:, 1]
    out["name_raw"] = df.business_name.fillna("").values
    out.to_parquet(dst, index=False)
    print(f"{dst.name}: {len(out):,} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(WORKERS) as pool:
        for split in ["train", "test"]:
            for src in ["source1", "source2", "source3"]:
                run(split, src, pool)
