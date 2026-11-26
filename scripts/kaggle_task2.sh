#!/usr/bin/env bash
# Bundle Task 2 code + course data as the private dataset abdul381/pa4-t2-code and push one stage kernel.
#   scripts/kaggle_task2.sh ops|attn|kv|mqar|b3 [prev_results_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=$1; PREV=${2:-}
git diff --quiet HEAD -- common task2 launchers/kaggle_task2_run.py || { echo "commit common/, task2/ and the launcher first"; exit 1; }
T=$(date +%Y%m%d-%H%M%S)
B=outputs/kaggle/t2_${STAGE}_$T/bundle; K=outputs/kaggle/t2_${STAGE}_$T/kernel
mkdir -p "$B/data/course/data" "$B/data/course/scripts" "$K"
rsync -a --exclude __pycache__ common task2 "$B/"
cp data/local_source_revisions.json "$B/data/"
cp data/course/SHA256SUMS.json "$B/data/course/"
cp data/course/scripts/mqar_generator.py "$B/data/course/scripts/"
for d in mqar kv_retrieval; do
  mkdir -p "$B/data/course/data/$d"
  for f in data/course/data/$d/*.gz; do cp "$f" "$B/data/course/data/$d/$(basename "$f").bin"; done
done
git rev-parse HEAD > "$B/CODE_SHA"
[ -n "$PREV" ] && cp -R "$PREV" "$B/prev_results"
printf '{"id":"abdul381/pa4-t2-code","title":"pa4-t2-code","licenses":[{"name":"other"}]}' > "$B/dataset-metadata.json"
if kaggle datasets status abdul381/pa4-t2-code >/dev/null 2>&1; then
  kaggle datasets version -p "$B" -r zip -m "code $(cut -c1-7 "$B/CODE_SHA") stage $STAGE"
else
  kaggle datasets create -p "$B" -r zip
fi
{ echo "STAGE = \"$STAGE\""; cat launchers/kaggle_task2_run.py; } > "$K/run.py"
cat > "$K/kernel-metadata.json" <<META
{"id": "abdul381/pa4-t2-$STAGE", "title": "pa4-t2-$STAGE", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["abdul381/pa4-t2-code"]}
META
echo "waiting for dataset to be ready"; sleep 90
kaggle kernels push -p "$K" --accelerator NvidiaTeslaT4
