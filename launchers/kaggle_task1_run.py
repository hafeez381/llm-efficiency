# Kaggle script kernel (T4, internet on): run one Task 1 stage from the private code dataset.
# STAGE is prepended by scripts/kaggle_task1.sh. Outputs land in /kaggle/working/results/task1.
import glob, os, shutil, subprocess, sys


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)


src = os.path.dirname(glob.glob("/kaggle/input/**/task1/run.py", recursive=True)[0])
root = os.path.dirname(src)
shutil.copytree(root, "/kaggle/working/le", dirs_exist_ok=True)
os.chdir("/kaggle/working/le")
# Kaggle's unzip depth for dataset folders varies, so place each locked file where the code expects it.
def place(pattern, dest, is_dir=False):
    hits = [h for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) if os.path.isdir(h) == is_dir]
    assert hits, f"not found in the code dataset: {pattern}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    (shutil.copytree(hits[0], dest, dirs_exist_ok=True) if is_dir else shutil.copy(hits[0], dest))
    print("placed", hits[0], "->", dest, flush=True)
place("public_locked", "data/course/data/public_locked", is_dir=True)
place("SHA256SUMS.json", "data/course/SHA256SUMS.json")
import gzip   # Kaggle stores uploaded .gz files decompressed; restore the names the code reads
for f in glob.glob("data/course/data/public_locked/*.jsonl"):
    with open(f, "rb") as src, gzip.open(f + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    print("recompressed", f, flush=True)
place("local_source_revisions.json", "data/local_source_revisions.json")
os.environ["CODE_SHA"] = open("CODE_SHA").read().strip()
sh(f"{sys.executable} -m pip install -q transformers==4.57.1 huggingface_hub==0.36.2")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
prev = [h for h in glob.glob("/kaggle/input/**/results/task1", recursive=True) if os.path.isdir(h)]   # stage B reuses stage A's AWQ scales and stats
out = "/kaggle/working/results/task1"
if prev:
    shutil.copytree(prev[0], out, dirs_exist_ok=True)
sh(f"{sys.executable} -m task1.run --stage {STAGE} --mode full --out {out} 2>&1 | tee /kaggle/working/task1_stage{STAGE}.log")
shutil.copytree("/kaggle/working/le/results/env", "/kaggle/working/results/env", dirs_exist_ok=True)   # keep GPU, versions and code sha
shutil.rmtree("/kaggle/working/le")   # keep only results and the log in the kernel output
