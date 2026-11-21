#!/usr/bin/env bash
# Fetch the PA4 course data repo at the pinned commit and prepare the public selections.
# Usage: scripts/setup_data.sh [--public] [--prefix-banks] [--all]
set -euo pipefail
COMMIT=6a0a9ec9da7ef3d313ee3036cfec493886723644
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/course"
if [ ! -d "$DEST/.git" ]; then
  git clone -q https://github.com/AbDu11aHHH/atml-pa4-datasets "$DEST"
fi
git -C "$DEST" fetch -q origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" checkout -q "$COMMIT"
# Keep the revision lock under version control in this repo; link it into the course checkout.
if [ -f "$ROOT/data/local_source_revisions.json" ] && [ ! -e "$DEST/data/local_source_revisions.json" ]; then
  cp "$ROOT/data/local_source_revisions.json" "$DEST/data/local_source_revisions.json"
fi
cd "$DEST"
# SHA256SUMS.json lists scripts/check_release_STAFF_LEGACY.py, which the release does not ship.
# Every other listed file must match (deviation recorded in the README).
python - <<'PY'
import json, hashlib, pathlib, sys
sums = json.load(open('SHA256SUMS.json'))
missing_ok = {'scripts/check_release_STAFF_LEGACY.py'}
bad = [k for k, v in sums.items() if k not in missing_ok and
       (not pathlib.Path(k).is_file() or hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest() != v)]
if bad: sys.exit(f'checksum failures: {bad}')
print(f'OK: {len(sums) - len(missing_ok)} course files match SHA256SUMS.json')
PY
python scripts/validate_assets.py
python -m unittest discover -s tests -q
if [ "$#" -gt 0 ]; then
  python scripts/setup_data.py "$@"
  [ -f data/local_source_revisions.json ] && cp data/local_source_revisions.json "$ROOT/data/local_source_revisions.json"
fi
