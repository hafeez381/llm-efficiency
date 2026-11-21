"""Small JSON/JSONL helpers and hashing shared by all tasks."""
import gzip, hashlib, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
COURSE = ROOT / "data" / "course"


def _open(path, mode="rt"):
    path = pathlib.Path(path)
    return gzip.open(path, mode, encoding="utf8") if path.suffix == ".gz" else open(path, mode, encoding="utf8")


def read_jsonl(path):
    with _open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def append_jsonl(path, row):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def write_json(path, obj):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj):
    """Hash of a JSON-serialisable object (token ID lists, configs)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
