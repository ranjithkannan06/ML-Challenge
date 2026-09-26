"""Installs and verifies everything the overnight run needs (called by SETUP.bat inside .venv).

1. NVIDIA driver present  2. PyTorch with a CUDA build the driver supports  3. pinned packages
4. GPU checks: PyTorch CUDA, XGBoost CUDA, cross-encoder forward pass  -> writes setup_ok.json
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIP = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]


def run(cmd) -> bool:
    print("$", " ".join(cmd[2:]) if cmd[:2] == [sys.executable, "-m"] else " ".join(cmd), flush=True)
    return subprocess.call(cmd) == 0


def driver_cuda() -> float:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        sys.exit("ERROR: nvidia-smi not found. Install/update the NVIDIA driver for the RTX A1000, reboot, run SETUP.bat again.")
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    if not m:
        sys.exit("ERROR: could not read the CUDA version from nvidia-smi. Update the NVIDIA driver.")
    print(out.split("\n\n")[0], flush=True)
    return float(m.group(1))


def torch_ok() -> bool:
    return subprocess.call([sys.executable, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"]) == 0


def main():
    cuda = driver_cuda()
    print(f"driver supports CUDA {cuda}", flush=True)
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    if not torch_ok():
        builds = [b for b, need in (("cu128", 12.8), ("cu126", 12.6), ("cu124", 12.4), ("cu121", 12.1),
                                    ("cu118", 11.8)) if cuda >= need]
        for b in builds:
            if run(PIP + ["torch", "--index-url", f"https://download.pytorch.org/whl/{b}"]) and torch_ok():
                break
            run([sys.executable, "-m", "pip", "uninstall", "-y", "torch"])
        if not torch_ok():
            sys.exit("ERROR: could not install a CUDA build of PyTorch. Update the NVIDIA driver and run SETUP.bat again.")
    if not run(PIP + ["-r", str(ROOT / "requirements.txt")]):
        print("pinned install failed; installing the same packages without version pins", flush=True)
        names = [l.split("==")[0] for l in (ROOT / "requirements.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        if not run(PIP + names):
            sys.exit("ERROR: package installation failed (check the internet connection) and run SETUP.bat again.")

    print("\n=== verifying GPU stack ===", flush=True)
    code = r'''
import json, sys, numpy as np, torch, xgboost as xgb, pandas, rapidfuzz, unidecode, transformers, pyarrow, sklearn, psutil
sys.path.insert(0, r"%s")
from ber.crossenc import load, score
assert torch.cuda.is_available()
gpu = torch.cuda.get_device_properties(0)
X = np.random.rand(20000, 20).astype("float32"); y = (X[:, 0] > 0.5).astype("float32")
b = xgb.train({"device": "cuda", "tree_method": "hist", "objective": "binary:logistic"}, xgb.DMatrix(X, y), 20)
tok, m = load(r"%s")
p = score(m, tok, ["Sai Systems Limited | noorwala rd ludhiana"], ["ਸਾਈ ਸਿਸਟਮਜ਼ ਲਿਮਟਿਡ | hosiery complex ludhiana"])
info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": gpu.name,
        "vram_gib": round(gpu.total_memory / 2**30, 1), "bf16": torch.cuda.is_bf16_supported(), "xgboost": xgb.__version__,
        "pandas": pandas.__version__, "transformers": transformers.__version__, "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "cross_encoder_forward": float(p[0])}
json.dump(info, open(r"%s", "w"), indent=2)
print(json.dumps(info, indent=2))
''' % (ROOT / "src", ROOT / "model" / "multilingual_minilm", ROOT / "setup_ok.json")
    if subprocess.call([sys.executable, "-c", code]) != 0:
        sys.exit("ERROR: GPU verification failed (see above).")
    info = json.load(open(ROOT / "setup_ok.json"))
    if info["vram_gib"] < 5.5:
        print(f"WARNING: GPU has only {info['vram_gib']} GiB; the run was tested on 6 GiB.")
    if info["ram_gib"] < 24:
        print(f"WARNING: {info['ram_gib']} GiB RAM; config.json fit_entities 300000 needs ~32 GiB. "
              "Lower fit_entities to 150000 on a 16 GiB machine.")
    print("\nREADY", flush=True)


if __name__ == "__main__":
    main()
