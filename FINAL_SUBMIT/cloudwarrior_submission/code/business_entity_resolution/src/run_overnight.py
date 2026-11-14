"""One-command overnight run (Windows or Linux): dataset check -> normalize -> GPU retrieval (train + test)
-> features -> XGBoost variants -> cross-encoder + stage 3 -> test inference -> official validator -> report.

Each phase is checkpointed (work/state/<phase>.done); re-running resumes after the last finished phase.
python src/run_overnight.py            # everything
python src/run_overnight.py --from infer   # redo from a phase
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
WORK = Path(os.environ.get("RUN_WORK", os.environ.get("A1000_WORK", str(ROOT / "work"))))
RESULTS = Path(os.environ.get("RUN_RESULTS", os.environ.get("A1000_RESULTS", str(ROOT / "results"))))
STATE = WORK / "state"
DEFAULTS = {"fit_entities": 300000, "val_entities": 40000, "hold_entities": 40000, "ce_entities": 150000,
            "ce_negatives": 8, "ce_max_minutes": 120, "ce_max_pairs": 2000000, "ce_band": [0.005, 0.995],
            "ce_top_k": 3, "ce_seeds": 1, "ce_batch": 64,
            "ce_models": [{"name": "minilm", "base": "model/multilingual_minilm"}],
            "use_neural": True, "neural_model": "intfloat/multilingual-e5-base", "neural_pairs": 500000,
            "neural_batch": 128, "neural_max_minutes": 60, "enc_batch": 512,
            "rev_ks": "c=2,d=2,n=1,a=1", "hop_anchors": 2, "hop_k": 6, "nn_k": 20, "nn_rev_k": 2, "key_cap": 20,
            "workers": 0, "infer_qchunk": 50000, "context_drop": 0.19, "retrieval_args": "", "dataset_zip": "",
            "dataset_dir": "", "skip_md5": False, "min_free_disk_gb": 120, "train_v0": True}
EXPECTED = {  # size, md5 of the official files (verified clean copy)
    "train/train_source1.tsv": (210069713, "1a0c98e43dad1babed3c99bca2c7b5bd"),
    "train/train_source2.tsv": (489301488, "a7bddba33ead4a85e6c088ad3b377fc2"),
    "train/train_source3.tsv": (503705637, "5df07bf109f55a292bdfaa8c983cfa20"),
    "train/train_ground_truth.tsv": (127015583, "3643443570b2c881c425d69c2d46e95d"),
    "test/test_source1.tsv": (175022086, "51a155b8c84bfefcf049e983f06c3cf4"),
    "test/test_source2.tsv": (509456422, "ff8aba5701829a622ac05b2765c4eb5b"),
    "test/test_source3.tsv": (506002772, "5f48d48594dea3ea1455549eb5233ad8"),
}
EST_MIN = {"check": 5, "prepare": 20, "retrieve_train": 45, "retrieve_test": 35, "neural": 100,
           "candidates_train": 45, "candidates_test": 35, "features": 60, "train": 35, "ce": 90, "infer": 120,
           "verify": 20, "report": 1}
LOG = None


def log(msg: str):
    """Print and append to results/run_log.txt."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:  # a failed console/log write (e.g. under memory pressure) must never kill the run
        print(line, flush=True)
        if LOG:
            LOG.write(line + "\n")
            LOG.flush()
    except OSError:
        pass


def keep_awake():
    """Stop Windows from sleeping while this process runs (no admin rights needed)."""
    if platform.system() == "Windows":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    f = Path(os.environ.get("RUN_CONFIG", os.environ.get("A1000_CONFIG", str(ROOT / "config_laptop.json"))))
    if not f.is_absolute() and not f.exists():
        f = ROOT / f
    if f.exists():
        cfg.update(json.load(open(f, encoding="utf-8")))
    for k in ("dataset_dir", "dataset_zip", "validator"):   # relative paths are relative to this code folder
        if cfg.get(k) and not Path(cfg[k]).is_absolute():
            cfg[k] = str((ROOT / cfg[k]).resolve())
    import psutil
    ram = psutil.virtual_memory().total / 2**30
    if ram < 24 and cfg["fit_entities"] > 150000:  # 300k fit entities need ~32 GB RAM in the train phase
        print(f"RAM {ram:.0f} GiB < 24 GiB: fit_entities {cfg['fit_entities']} -> 150000", flush=True)
        cfg["fit_entities"] = 150000
    return cfg


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def find_dataset(cfg: dict) -> Path:
    """Locate/extract the dataset into work/dataset and the official validator into work/utils."""
    ds, utils = WORK / "dataset", WORK / "utils"
    if cfg["dataset_dir"]:
        src = Path(cfg["dataset_dir"])
        if not (src / "train").exists():
            raise SystemExit(f"STOP: dataset_dir {src} has no train/ folder")
        return src
    if all((ds / k).exists() for k in EXPECTED) and (utils / "validate_submission.py").exists():
        return ds
    zips = [Path(cfg["dataset_zip"])] if cfg["dataset_zip"] else sorted((ROOT / "input").glob("*.zip"))
    if not zips:
        raise SystemExit("STOP: put the challenge zip (6ab10eb3b23ba_student_resource.zip) into the 'input' folder")
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
            want = {}
            for n in names:
                for k in EXPECTED:
                    if n.endswith("dataset/" + k):
                        want[n] = ds / k
                if n.endswith("utils/validate_submission.py"):
                    want[n] = utils / "validate_submission.py"
            if len([v for v in want.values() if v.parent != utils]) < len(EXPECTED):
                log(f"{z.name}: not the challenge zip (dataset files missing), skipped")
                continue
            for n, dst in want.items():
                dst.parent.mkdir(parents=True, exist_ok=True)
                log(f"extracting {n}")
                with zf.open(n) as fi, open(dst, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
            return ds
    raise SystemExit("STOP: no zip in 'input' contains student_resource/dataset/train and test files")


def phase_check(cfg: dict) -> Path:
    """Environment, disk and dataset integrity."""
    import psutil
    import torch
    import xgboost
    log(f"python {sys.version.split()[0]}, torch {torch.__version__} (cuda {torch.version.cuda}), xgboost {xgboost.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("STOP: CUDA GPU not available to PyTorch (run SETUP.bat again)")
    pr = torch.cuda.get_device_properties(0)
    log(f"GPU {pr.name}, {pr.total_memory / 2**30:.1f} GiB; RAM {psutil.virtual_memory().total / 2**30:.1f} GiB; "
        f"CPU threads {os.cpu_count()}")
    free = shutil.disk_usage(ROOT).free / 2**30
    log(f"free disk {free:.0f} GiB")
    if free < cfg["min_free_disk_gb"]:
        raise SystemExit(f"STOP: need >= {cfg['min_free_disk_gb']} GiB free disk on this drive, have {free:.0f}")
    ds = find_dataset(cfg)
    if cfg["skip_md5"]:
        log("md5 check skipped (config)")
    else:
        for k, (size, h) in EXPECTED.items():
            f = ds / k
            if not f.exists() or f.stat().st_size != size or md5(f) != h:
                raise SystemExit(f"STOP: {k} is missing or corrupted (size/md5 mismatch). Re-copy the original zip.")
            log(f"ok  {k}")
    val = WORK / "utils" / "validate_submission.py"
    if not val.exists() and not cfg["dataset_dir"]:
        raise SystemExit("STOP: official validator not found in the zip")
    return ds


def run_script(name: str, script: str, args: list, env: dict) -> int:
    """Run one phase script as a subprocess, streaming its output to console and log."""
    cmd = [sys.executable, "-u", str(SRC / script)] + [str(a) for a in args]
    log(f"$ {' '.join(cmd[2:])}")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        if "Warning" in line or "warn(" in line:
            continue
        try:  # never let a failed console/log write kill the run
            print(line, flush=True)
            LOG.write(line + "\n")
            LOG.flush()
        except OSError:
            pass
        tail = (tail + [line])[-80:]
    p.wait()
    if p.returncode:
        (RESULTS / "ERROR.txt").write_text(f"phase {name} failed (exit {p.returncode})\n\n" + "\n".join(tail),
                                           encoding="utf-8")
    return p.returncode


def report(cfg: dict, timings: dict):
    """RESULTS.md + send_to_claude.zip (small summaries only)."""
    rows, meta_h = [], {}
    for v in ("V0", "V1", "V2"):
        b = WORK / "artifacts" / "models" / v / "bundle.json"
        if not b.exists():
            continue
        meta = json.load(open(b))
        meta_h[v] = meta.get("holdout", {})
        ver = RESULTS / f"output_{v}" / "verify.json"
        vj = json.load(open(ver)) if ver.exists() else {}
        r = meta["val"]
        rows.append((v, r, vj.get("validator_pass"), vj.get("checks", {})))
    desc = {"V0": "reference: old feature set on the same candidates", "V1": "135 features (incl. channel + "
            "competition) + sibling", "V2": "V1 + cross-encoder(s) (stage 3)"}
    ok = [x for x in rows if x[2]]
    best = max(ok, key=lambda x: meta_h.get(x[0], {}).get("macro_f05", x[1]["macro_f05"])) if ok else None
    lines = ["# CLOUD run: results", "",
             f"Finished {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| Variant | What | Val macro F0.5 | Holdout F0.5 | Precision | Recall | India | US | Validator | Test matches |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v, r, vp, ch in rows:
        hf = meta_h.get(v, {}).get("macro_f05", float("nan"))
        lines.append(f"| {v} | {desc[v]} | {r['macro_f05']:.5f} | {hf:.5f} | {r['precision']:.4f} | {r['recall']:.4f} | "
                     f"{r.get('f05_India', float('nan')):.4f} | {r.get('f05_US', float('nan')):.4f} | "
                     f"{'PASS' if vp else ('FAIL' if vp is False else '-')} | {ch.get('final_matches', '-')} |")
    lines += ["", "Previous best: untouched holdout 0.98361, public leaderboard 0.974479.", ""]
    rj = RESULTS / "recall_train.json"
    g1 = json.load(open(rj))["overall"]["union_recall"] if rj.exists() else float("nan")
    g2 = max((meta_h.get(v, {}).get("macro_f05", float("nan")) for v, *_ in rows), default=float("nan"))
    fr = json.load(open(rj))["overall"]["forward_recall"] if rj.exists() else float("nan")
    lines += ["## Gates (target 0.9938 on the leaderboard)", "",
              "| Gate | Measured | Target | Status |", "|---|---|---|---|",
              f"| G1 candidate recall (validation + holdout) | {g1:.4f} (forward only {fr:.4f}) | >= 0.9950 | "
              f"{'PASS' if g1 >= 0.995 else 'FAIL'} |",
              f"| G2 untouched holdout macro F0.5 (best variant) | {g2:.5f} | >= 0.99550 | {'PASS' if g2 >= 0.9955 else 'FAIL'} |",
              "", "The leaderboard has been 0.006-0.008 below the holdout so far; G2 is the number to watch.", ""]
    if best:
        lines += [f"**Recommended upload: `results/output_{best[0]}/matching_results.tsv`** "
                  f"(highest untouched-holdout F0.5 {meta_h.get(best[0], {}).get('macro_f05', float('nan')):.5f} among outputs that passed the validator).", ""]
    lines += ["## Phase timings (minutes)", ""] + [f"- {k}: {v / 60:.1f}" for k, v in timings.items()]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    small = ["RESULTS.md", "run_log.txt", "train_summary.json", "ce_summary.json", "infer_stats.json", "recall_train.json",
             "biencoder_train.json",
             "importance_V0.csv", "importance_V1.csv", "importance_V2.csv", "ERROR.txt", "timings.json"]
    with zipfile.ZipFile(RESULTS / "send_to_claude.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for s in small:
            if (RESULTS / s).exists():
                z.write(RESULTS / s, s)
        for v in ("V0", "V1", "V2"):
            for f in (RESULTS / f"output_{v}" / "verify.json", WORK / "artifacts" / "models" / v / "bundle.json"):
                if f.exists():
                    z.write(f, f"{v}_{f.name}")
    log("\n".join(lines))
    if best:
        package(best[0])


def package(variant: str):
    """results/final_submission/: output/ (both TSVs), code/business_entity_resolution/ (no data, no weights),
    Documentation.md, zipped as results/final_submission.zip (challenge layout)."""
    fin = RESULTS / "final_submission"
    if fin.exists():
        shutil.rmtree(fin)
    (fin / "output").mkdir(parents=True)
    for f in ("matching_results.tsv", "candidate_pairs.tsv"):
        shutil.copy(RESULTS / f"output_{variant}" / f, fin / "output" / f)
    code = fin / "code" / "business_entity_resolution"
    shutil.copytree(ROOT, code, ignore=shutil.ignore_patterns("work", "results", "__pycache__", "*.safetensors",
                                                             "*.bin", ".ipynb_checkpoints", "smoke_data"))
    doc = ROOT / "Documentation.md"
    if doc.exists():
        text = doc.read_text(encoding="utf-8")
        res = (RESULTS / "RESULTS.md").read_text(encoding="utf-8") if (RESULTS / "RESULTS.md").exists() else ""
        (fin / "Documentation.md").write_text(text + "\n\n## Measured results of this run\n\n" + res, encoding="utf-8")
    zp = RESULTS / "final_submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in fin.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(fin))
    log(f"final package: {zp} (variant {variant})")


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    LOG = open(RESULTS / "run_log.txt", "a", encoding="utf-8")
    keep_awake()
    cfg = load_config()
    log(f"=== run started; config {json.dumps(cfg)}")
    if (RESULTS / "ERROR.txt").exists():
        (RESULTS / "ERROR.txt").unlink()
    order = list(EST_MIN)
    if args.start:
        if args.start not in order:
            raise SystemExit(f"--from must be one of {order}")
        for ph in order[order.index(args.start):]:
            (STATE / f"{ph}.done").unlink(missing_ok=True)
    ds = phase_check(cfg) if not (STATE / "check.done").exists() else Path(json.load(open(STATE / "check.done"))["dataset"])
    (STATE / "check.done").write_text(json.dumps({"dataset": str(ds)}))
    workers = cfg["workers"] or max(2, min(30, (os.cpu_count() or 4) - 2))
    env = dict(os.environ, BER_DATA=str(ds), BER_ARTIFACTS=str(WORK / "artifacts"), BER_RESULTS=str(RESULTS),
               BER_WORKERS=str(workers), PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="true",
               BER_SKIP_V0="0" if cfg.get("train_v0", True) else "1")
    validator = (Path(cfg["dataset_dir"]).parent / "utils" / "validate_submission.py") if cfg["dataset_dir"] \
        else WORK / "utils" / "validate_submission.py"
    if cfg.get("validator"):  # explicit path (e.g. Kaggle, where inputs are extracted to read-only folders)
        validator = Path(cfg["validator"])
    ra = cfg["retrieval_args"].split()
    sets = ["--fit", cfg["fit_entities"], "--val", cfg["val_entities"], "--hold", cfg["hold_entities"]]
    ce_models = [dict(m, base=str(ROOT / m["base"]) if (ROOT / m["base"]).exists() else m["base"]) for m in cfg["ce_models"]]
    chan = ["--rev-ks", cfg["rev_ks"], "--hop-anchors", cfg["hop_anchors"], "--hop-k", cfg["hop_k"], "--nn-k", cfg["nn_k"],
            "--nn-rev-k", cfg["nn_rev_k"], "--key-cap", cfg["key_cap"]] + sets + ["--aux", cfg["ce_entities"]]
    phases = [
        ("prepare", "prepare.py", [], False),
        ("retrieve_train", "retrieve.py", ["--split", "train", "--queries", "all"] + ra, False),
        ("retrieve_test", "retrieve.py", ["--split", "test", "--queries", "all"] + ra, False),
        ("neural", "neural.py", ["--model", cfg["neural_model"], "--pairs", cfg["neural_pairs"], "--batch",
                                 cfg["neural_batch"], "--max-minutes", cfg["neural_max_minutes"], "--enc-batch",
                                 cfg["enc_batch"]] + sets + ["--aux", cfg["ce_entities"]], True),
        ("candidates_train", "candidates.py", ["--split", "train"] + chan, False),
        ("candidates_test", "candidates.py", ["--split", "test"] + chan, False),
        ("features", "features.py", sets + ["--ce", cfg["ce_entities"], "--ce-neg", cfg["ce_negatives"],
                                            "--context-drop", cfg["context_drop"]], False),
        ("train", "train.py", [], False),
        ("ce", "ce_stage.py", ["--models", json.dumps(ce_models), "--seeds", cfg["ce_seeds"], "--top-k", cfg["ce_top_k"],
                               "--lo", cfg["ce_band"][0], "--hi", cfg["ce_band"][1], "--max-minutes",
                               cfg["ce_max_minutes"], "--max-pairs", cfg["ce_max_pairs"], "--batch", cfg["ce_batch"]], True),
        ("infer", "infer.py", ["--qchunk", cfg["infer_qchunk"]], False),
    ]
    if not cfg["use_neural"]:
        phases = [ph for ph in phases if ph[0] != "neural"]
    if not cfg.get("use_ce", True):  # fast mode: no cross-encoder stage
        phases = [ph for ph in phases if ph[0] != "ce"]
    timings = json.load(open(RESULTS / "timings.json")) if (RESULTS / "timings.json").exists() else {}
    t_run = time.time()
    for name, script, a, optional in phases:
        if (STATE / f"{name}.done").exists():
            log(f"--- {name}: already done, skipped")
            continue
        remaining = sum(EST_MIN[p] for p in order[order.index(name):] if not (STATE / f"{p}.done").exists())
        log(f"--- {name} (estimated remaining for the whole run: ~{remaining // 60}h {remaining % 60:02d}m)")
        t0 = time.time()
        rc = run_script(name, script, a, env)
        if rc:  # one automatic retry: transient GPU/driver errors should not stop an unattended run
            log(f"!!! {name} failed (exit {rc}); retrying once in 2 minutes")
            time.sleep(120)
            rc = run_script(name, script, a, env)
        timings[name] = time.time() - t0
        json.dump(timings, open(RESULTS / "timings.json", "w"), indent=2)
        if rc:
            if optional:
                log(f"!!! {name} failed (optional phase) - continuing without it; see results/ERROR.txt")
                shutil.rmtree(WORK / "artifacts" / "models" / "V2", ignore_errors=True)
                shutil.copy(RESULTS / "ERROR.txt", RESULTS / f"ERROR_{name}.txt")
                (STATE / f"{name}.done").write_text("failed")
                continue
            log(f"!!! {name} FAILED - see results/ERROR.txt. Fix the cause, then run RUN.bat again (it resumes here).")
            report(cfg, timings)
            sys.exit(1)
        (STATE / f"{name}.done").write_text("ok")
        log(f"--- {name} done in {timings[name] / 60:.1f} min")
    if not (STATE / "verify.done").exists():
        t0 = time.time()
        for v in ("V0", "V1", "V2"):
            out = RESULTS / f"output_{v}"
            if (out / "matching_results.tsv").exists():
                rc = run_script(f"verify_{v}", "verify.py", ["--out", out, "--validator", validator], env)
                log(f"verify {v}: {'PASS' if rc == 0 else 'FAIL'}")
        timings["verify"] = time.time() - t0
        (STATE / "verify.done").write_text("ok")
    json.dump(timings, open(RESULTS / "timings.json", "w"), indent=2)
    report(cfg, timings)
    log(f"=== ALL DONE in {(time.time() - t_run) / 3600:.1f} h. Open results/RESULTS.md; "
        f"send results/send_to_claude.zip to Claude.")


if __name__ == "__main__":
    main()
