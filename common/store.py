"""Off-machine copies: upload to the private Hub artifacts repo and verify sha256 (working doc D18)."""
import pathlib
from .io import sha256_file

REPO = "hafeez381/llm-efficiency-artifacts"


def upload(local, remote_path, repo=REPO):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(local), path_in_repo=remote_path, repo_id=repo)
    got = hf_hub_download(repo, remote_path, force_download=True)
    want = sha256_file(local)
    if sha256_file(got) != want:
        raise RuntimeError(f"sha256 mismatch after upload: {remote_path}")
    return want
