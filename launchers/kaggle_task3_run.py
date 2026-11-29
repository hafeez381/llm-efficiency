# Kaggle script kernel (T4, internet on) for Task 3. STAGE is prepended by scripts/kaggle_task3.sh.
# Outputs land in /kaggle/working/results/{task3,env}.
import glob, os, shutil, subprocess, sys

src = os.path.dirname(glob.glob("/kaggle/input/**/task3/specdec.py", recursive=True)[0])
shutil.copytree(os.path.dirname(src), "/kaggle/working/le", dirs_exist_ok=True)
os.chdir("/kaggle/working/le")
for f in glob.glob("**/*.gz.bin", recursive=True):               # .gz files travel as *.gz.bin
    os.rename(f, f[:-4])
os.environ["CODE_SHA"] = open("CODE_SHA").read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "huggingface_hub==0.36.2", "peft==0.17.1"], check=True)
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)

R = "/kaggle/working/results/task3"
os.makedirs(R, exist_ok=True)
if os.path.isdir("prev_results"):                       # adapters and banks from earlier stages
    shutil.copytree("prev_results", R, dirs_exist_ok=True)
os.makedirs("results", exist_ok=True)
if not os.path.exists("results/task3"):
    os.symlink(R, "results/task3")                       # modules write to results/task3/...
CB = f"{R}/banks/course_prefix_banks_locked.jsonl.gz"
STAGES = {
    "smoke": ["task3.course_banks --limit 3", "task3.banks --what exact_spec --limit 3",
              *[f"task3.distill --method {m} --seed {s} --mode smoke" for m in ("off_policy", "on_policy") for s in (6304, 6305)],
              "task3.banks --what students --limit 3", f"task3.align --course-bank {CB} --limit 12",
              "task3.quality --limit 2", "task3.bench --gamma 4 --mode smoke"],
    "prep": ["task3.course_banks", "task3.banks --what exact_spec"],
    "train_on": [f"task3.distill --method on_policy --seed {s}" for s in (6304, 6305)],
    "train_off": [f"task3.distill --method off_policy --seed {s}" for s in (6304, 6305)],
    "train": [f"task3.distill --method {m} --seed {s}" for m in ("off_policy", "on_policy") for s in (6304, 6305)],
    "d4": ["task3.bench --gamma 4"],
    "align": [f"task3.align --course-bank {CB}"],
    "pure": ["task3.banks --what teacher_pure", f"task3.align --course-bank {CB}"],
    "d2c": ["task3.bench --gamma 2", "task3.banks --what students", f"task3.align --course-bank {CB}", "task3.quality"],
}
failed = []
for cmd in STAGES[STAGE]:
    print("+", cmd, flush=True)
    log = f"/kaggle/working/{cmd.split()[0].split('.')[1]}.log"
    rc = subprocess.run(["bash", "-o", "pipefail", "-c", f"{sys.executable} -m {cmd} 2>&1 | tee -a {log}"]).returncode
    if rc:
        failed.append((cmd, rc))
        if STAGE == "smoke":
            continue
    if os.path.isdir("results/env"):
        shutil.copytree("results/env", "/kaggle/working/results/env", dirs_exist_ok=True)
os.chdir("/kaggle/working")
shutil.rmtree("/kaggle/working/le")
assert not failed, f"failed: {failed}"
