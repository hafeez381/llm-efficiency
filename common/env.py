"""Record the run environment the spec asks for: versions, device, precision, backend, revisions."""
import os, platform, subprocess, sys, time
from .io import ROOT, read_json, write_json


def capture(tag, **extra):
    import torch, transformers, huggingface_hub
    info = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "huggingface_hub": huggingface_hub.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "code_sha": os.environ.get("CODE_SHA"),
        "git_sha": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
        "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.split("\n"),
    }
    lock = ROOT / "data" / "local_source_revisions.json"
    if lock.exists():
        info["source_revisions"] = read_json(lock)["revisions"]
    info.update(extra)
    write_json(ROOT / "results" / "env" / f"{tag}.json", info)
    return info


def revision(name):
    """Pinned HF commit for a source named in the course lock (e.g. 'model_base', 'model_target')."""
    return read_json(ROOT / "data" / "local_source_revisions.json")["revisions"][name]
