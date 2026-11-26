# Kaggle script kernel (T4, internet on) for Task 2. STAGE is prepended by scripts/kaggle_task2.sh.
# Outputs land in /kaggle/working/results/{task2,env}.
import glob, os, shutil, subprocess, sys

src = os.path.dirname(glob.glob("/kaggle/input/**/task2/mqar_train.py", recursive=True)[0])
shutil.copytree(os.path.dirname(src), "/kaggle/working/le", dirs_exist_ok=True)
os.chdir("/kaggle/working/le")
# Course files travel as *.gz.bin so Kaggle cannot unzip them and break the SHA256SUMS check.
for f in glob.glob("data/course/**/*.gz.bin", recursive=True):
    os.rename(f, f[:-4])
os.environ["CODE_SHA"] = open("CODE_SHA").read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "huggingface_hub==0.36.2"], check=True)
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)

R = "/kaggle/working/results/task2"
if os.path.isdir("prev_results"):                       # b3 reuses the B1/B2 checkpoints and logs
    shutil.copytree("prev_results", R, dirs_exist_ok=True)
STAGES = {
    "ops": [f"task2.bench_attn --mode full --out {R}/attn",
            f"task2.mqar_eval --what sweep --mode full --out {R}/mqar",
            f"task2.kv_run --mode full --out {R}/kv",
            f"task2.kv_bench --mode full --out {R}/kv"],
    "attn": [f"task2.bench_attn --mode full --out {R}/attn"],
    "kv": [f"task2.kv_run --mode full --out {R}/kv"],
    "mqar": [f"task2.mqar_train --group b1b2 --mode full --out {R}/mqar"],
    "b3": [f"task2.mqar_train --group b3 --mode full --out {R}/mqar",
           f"task2.mqar_eval --what test --mode full --out {R}/mqar"],
}
failed = []
for cmd in STAGES[STAGE]:
    print("+", cmd, flush=True)
    log = f"/kaggle/working/{cmd.split()[0].split('.')[1]}.log"
    rc = subprocess.run(["bash", "-o", "pipefail", "-c", f"{sys.executable} -m {cmd} 2>&1 | tee {log}"]).returncode
    if rc:
        failed.append((cmd, rc))
    if os.path.isdir("results/env"):                    # keep GPU, versions and code sha
        shutil.copytree("results/env", "/kaggle/working/results/env", dirs_exist_ok=True)
os.chdir("/kaggle/working")
shutil.rmtree("/kaggle/working/le")
assert not failed, f"failed: {failed}"
