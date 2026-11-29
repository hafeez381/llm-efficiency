#!/usr/bin/env bash
# Bundle Task 3 code + course data as the private dataset abdul381/pa4-t3-code and push one stage kernel.
#   scripts/kaggle_task3.sh smoke|prep|train|train_on|train_off|d4|d2c|align|pure [prev_results_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=$1; PREV=${2:-}
git diff --quiet HEAD -- common task3 launchers/kaggle_task3_run.py || { echo "commit common/, task3/ and the launcher first"; exit 1; }
T=$(date +%Y%m%d-%H%M%S)
B=outputs/kaggle/t3_${STAGE}_$T/bundle; K=outputs/kaggle/t3_${STAGE}_$T/kernel
mkdir -p "$B/data/course/data" "$B/data/course/scripts" "$K"
rsync -a --exclude __pycache__ common task3 "$B/"
cp data/local_source_revisions.json "$B/data/"
cp data/course/SHA256SUMS.json "$B/data/course/"
cp data/course/scripts/setup_data.py data/course/scripts/data_io.py "$B/data/course/scripts/"
cp data/course/data/local_source_revisions.json "$B/data/course/data/"
mkdir -p "$B/data/course/data/public_locked" "$B/data/course/data/short_form" "$B/data/course/data/public_manifests"
cp data/course/data/short_form/*.jsonl "$B/data/course/data/short_form/"
cp data/course/data/public_manifests/*.json* "$B/data/course/data/public_manifests/"
for f in data/course/data/public_locked/gsm8k_*.gz; do cp "$f" "$B/data/course/data/public_locked/$(basename "$f").bin"; done
git rev-parse HEAD > "$B/CODE_SHA"
[ -n "$PREV" ] && cp -R "$PREV" "$B/prev_results"
[ -n "$PREV" ] && find "$B/prev_results" -name "*.gz" -exec mv {} {}.bin \;   # Kaggle would decompress .gz
printf '{"id":"abdul381/pa4-t3-code","title":"pa4-t3-code","licenses":[{"name":"other"}]}' > "$B/dataset-metadata.json"
if kaggle datasets status abdul381/pa4-t3-code >/dev/null 2>&1; then
  kaggle datasets version -p "$B" -r zip -m "code $(cut -c1-7 "$B/CODE_SHA") stage $STAGE"
else
  kaggle datasets create -p "$B" -r zip
fi
{ echo "STAGE = \"$STAGE\""; cat launchers/kaggle_task3_run.py; } > "$K/run.py"
cat > "$K/kernel-metadata.json" <<META
{"id": "abdul381/pa4-t3-$STAGE", "title": "pa4-t3-$STAGE", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["abdul381/pa4-t3-code"]}
META
echo "waiting for dataset to be ready"; sleep 90
kaggle kernels push -p "$K" --accelerator NvidiaTeslaT4
