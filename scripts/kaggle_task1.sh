#!/usr/bin/env bash
# Bundle code + locked data as the private dataset abdul381/pa4-t1-code and push one Task 1 stage kernel.
# usage: scripts/kaggle_task1.sh A|B [results_dir_to_include]
set -euo pipefail
STAGE=$1; PREV=${2:-}; LOW=$(echo "$STAGE" | tr A-Z a-z)
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain -- common task1)" || { echo "commit code first"; exit 1; }
B=outputs/kaggle/t1_bundle; K=outputs/kaggle/t1_stage$STAGE
rm -rf "$B" "$K"; mkdir -p "$B/data/course/data" "$K"
cp -r common task1 "$B/"; find "$B" -name __pycache__ -prune -exec rm -rf {} +
cp data/local_source_revisions.json "$B/data/"
cp data/course/SHA256SUMS.json "$B/data/course/"
cp -r data/course/data/public_locked "$B/data/course/data/"
git rev-parse HEAD > "$B/CODE_SHA"
[ -n "$PREV" ] && mkdir -p "$B/results" && cp -r "$PREV" "$B/results/task1"
cat > "$B/dataset-metadata.json" <<J
{"title": "pa4-t1-code", "id": "abdul381/pa4-t1-code", "licenses": [{"name": "CC0-1.0"}]}
J
if kaggle datasets status abdul381/pa4-t1-code >/dev/null 2>&1; then
  kaggle datasets version -p "$B" -r zip -m "code $(cat "$B/CODE_SHA" | cut -c1-7) stage $STAGE"
else
  kaggle datasets create -p "$B" -r zip
fi
{ echo "STAGE = \"$STAGE\""; cat launchers/kaggle_task1_run.py; } > "$K/run.py"
cat > "$K/kernel-metadata.json" <<J
{"id": "abdul381/pa4-t1-stage-$LOW", "title": "pa4-t1-stage-$LOW", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
 "dataset_sources": ["abdul381/pa4-t1-code"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
J
echo "waiting for dataset to be ready"; python3 -c "import time; time.sleep(60)"
kaggle kernels push -p "$K" --accelerator NvidiaTeslaT4
