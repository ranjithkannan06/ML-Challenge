"""Normalize all source files once and cache as parquet ({BER_ARTIFACTS}/norm)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.business_entity_resolution.v2.config import DATA, V2, WORKERS  # noqa: E402
from src.business_entity_resolution.v2.text import normalize_rows  # noqa: E402

OUT = V2 / "norm"
CHUNK = 50_000


def run(split: str, src: str, pool: Pool):
    dst = OUT / f"{split}_{src}.parquet"
    if dst.exists():
        print("skip", dst.name)
        return
    t0 = time.time()
    df = pd.read_csv(DATA / split / f"{split}_{src}.tsv", sep="\t", dtype=str, keep_default_na=False,
                     na_values=[""])
    rows = list(zip(df.business_name.tolist(), df.business_address.tolist()))
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    res = [r for part in pool.imap(normalize_rows, chunks) for r in part]
    out = pd.DataFrame(res, columns=["name_n", "name_k", "addr_n"])
    out.insert(0, "entity_id", df.entity_id.values)
    out.insert(1, "country", df.country.fillna("UNK").values)
    out.to_parquet(dst, index=False)
    print(f"{dst.name}: {len(out):,} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(WORKERS) as pool:
        for split in ["train", "test"]:
            for src in ["source1", "source2", "source3"]:
                run(split, src, pool)
