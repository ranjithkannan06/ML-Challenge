"""Environment-driven paths so the pipeline runs unchanged locally and on Colab."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("BER_DATA", r"D:\ml\student_resource\dataset"))
V2 = Path(os.environ.get("BER_ARTIFACTS", str(ROOT / "artifacts" / "v2")))
SPLITS = ROOT / "artifacts" / "splits"
MODELS = V2 / "models"
WORKERS = int(os.environ.get("BER_WORKERS", max(1, (os.cpu_count() or 2) - 1)))

# pandas 2.x (Colab): use Arrow-backed strings like pandas 3 to halve string memory
if int(pd.__version__.split(".")[0]) < 3:
    try:
        pd.options.future.infer_string = True
    except (AttributeError, KeyError):
        pass
