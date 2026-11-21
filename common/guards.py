"""Runtime integrity guards (working doc section 2). They raise, never warn.

Task-specific guards that need model or data objects live next to the task code and call
these primitives, so every check fails the same way.
"""
import json, pathlib, subprocess
from .io import COURSE, ROOT, sha256_file, read_json


class GuardError(AssertionError):
    pass


def check(cond, msg):
    if not cond:
        raise GuardError(msg)


# Shipped in SHA256SUMS.json but absent from the course release (see README deviations).
_MISSING_IN_RELEASE = {"scripts/check_release_STAFF_LEGACY.py"}


def assert_locked_data(relative):
    """A bundled course file matches SHA256SUMS.json; generated files require the revision lock."""
    sums = read_json(COURSE / "SHA256SUMS.json")
    path = COURSE / relative
    if relative in sums:
        check(path.is_file() and sha256_file(path) == sums[relative], f"course file changed or missing: {relative}")
    else:
        check((ROOT / "data" / "local_source_revisions.json").is_file(), "revision lock missing; run setup_data.sh --public")
        check(path.is_file(), f"generated data missing: {relative}")
    return path


def assert_same(label, a, b):
    check(a == b, f"{label}: {a!r} != {b!r}")


def assert_disjoint(label, a, b):
    inter = set(a) & set(b)
    check(not inter, f"{label}: {len(inter)} overlapping items, e.g. {sorted(inter)[:3]}")


def assert_budget(label, used, budget):
    check(used <= budget, f"{label}: {used} bytes exceed budget {budget}")


def assert_within(label, value, target, tol):
    check(abs(value - target) <= tol, f"{label}: {value} differs from {target} by more than {tol}")


def assert_no_keys(label, record, forbidden):
    present = set(record) & set(forbidden)
    check(not present, f"{label}: forbidden fields reached the policy: {sorted(present)}")


def commit_time(path):
    """Unix time of the last commit touching `path`, or None if uncommitted or dirty."""
    rel = str(pathlib.Path(path).resolve().relative_to(ROOT))
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", rel], capture_output=True, text=True).stdout.strip()
    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%ct", "--", rel], capture_output=True, text=True).stdout.strip()
    return None if dirty or not out else int(out)


def assert_committed_before(config_path, result_paths):
    """A frozen config (allocations, B3 intervention) is committed before any held-out result exists."""
    t = commit_time(config_path)
    check(t is not None, f"{config_path} must be committed and clean before held-out evaluation")
    for r in result_paths:
        meta = json.loads(pathlib.Path(r).read_text()).get("created_unix")
        check(meta is None or meta > t, f"{r} predates the commit of {config_path}")
