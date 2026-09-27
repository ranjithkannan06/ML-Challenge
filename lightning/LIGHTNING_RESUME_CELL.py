# LIGHTNING: FIX + RESUME + WAIT (one cell). Paste into a new notebook cell and run it.
# 1) patches candidates.py to use less RAM, 2) restarts the run with low-memory settings (resumes after the last
# finished phase), 3) prints progress every 5 min, 4) shows the results and prepares the upload file at the end.
import os, json, sys, time, shutil, subprocess, psutil
from pathlib import Path
from IPython.display import Markdown, display

HOME = Path("/teamspace/studios/this_studio")
RESULTS, LOG, PID_FILE = HOME / "results", HOME / "results" / "console_full.log", HOME / "run.pid"
CODE = next(HOME.glob("**/business_entity_resolution/run_pipeline.py")).parent

# 1) low-RAM patch: build the second-hop anchor matrix in chunks instead of all at once
cand = CODE / "src" / "candidates.py"
s = cand.read_text(encoding="utf-8")
old = '                va_c, _ = view(vectorize(pool, proj, tg.iloc[ua]), "c")\n'
new = ('                va_c = torch.empty((len(ua), 512), dtype=torch.float16)\n'
       '                for a0 in range(0, len(ua), 200_000):\n'
       '                    va_c[a0:a0 + 200_000] = view(vectorize(pool, proj, tg.iloc[ua[a0:a0 + 200_000]]), "c")[0]\n')
if old in s:
    cand.write_text(s.replace(old, new), encoding="utf-8")
    print("patched candidates.py (low RAM)")
else:
    print("candidates.py already patched")

def alive(pid):
    try:
        os.kill(pid, 0); return True
    except Exception:
        return False

# 2) restart only if nothing is running
pid = int(PID_FILE.read_text()) if PID_FILE.exists() else -1
if alive(pid):
    print("already running, pid", pid)
else:
    cfg = json.load(open(HOME / "run_config.json"))
    cfg.update({"rev_ks": "c=2,n=1", "hop_anchors": 1, "workers": 2, "infer_qchunk": 15000})
    json.dump(cfg, open(HOME / "run_config.json", "w"), indent=2)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "BER_CAND_BLOCK": "150000"}
    with open(LOG, "a", encoding="utf-8") as logf:
        proc = subprocess.Popen([sys.executable, "-u", str(CODE / "run_pipeline.py"), "--config",
                                 str(HOME / "run_config.json"), "--work", str(HOME / "ber_work"),
                                 "--results", str(RESULTS)],
                                stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    pid = proc.pid
    PID_FILE.write_text(str(pid))
    print("resumed, pid", pid)

# 3) wait, printing progress (stopping this cell does NOT stop the run; re-run the cell to keep watching)
last = ""
while alive(pid):
    lines = [l.rstrip() for l in open(LOG, encoding="utf-8", errors="replace") if l.strip()]
    vm = psutil.virtual_memory()
    msg = lines[-1][:140] if lines else ""
    print(time.strftime("%H:%M:%S"), f"| RAM {vm.used / 2**30:.1f}/{vm.total / 2**30:.0f} GiB",
          "|", msg if msg != last else "(working...)", flush=True)
    last = msg
    time.sleep(300)

# 4) results
print("\n=== pipeline process ended ===")
res = RESULTS / "RESULTS.md"
if res.exists():
    display(Markdown(res.read_text()))
    best = next((l.split("`")[1].split("/")[1] for l in res.read_text().splitlines() if "Recommended upload" in l), None)
    if best:
        up = HOME / "UPLOAD_THIS"; up.mkdir(exist_ok=True)
        shutil.copy(RESULTS / best / "matching_results.tsv", up / "matching_results.tsv")
        print("UPLOAD FILE READY:", up / "matching_results.tsv", "(right-click -> Download)")
else:
    print("stopped before finishing. Last log lines:")
    print("\n".join(open(LOG, encoding="utf-8", errors="replace").read().splitlines()[-30:]))
    print("\n-> send a screenshot. Running this same cell again resumes from the last finished phase.")
