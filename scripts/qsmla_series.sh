#!/usr/bin/env bash
# One fresh build and a fixed, reproducible single-call screen. No log glob over old runs.
set -euo pipefail
cd "$(dirname "$0")/.."
device="${1:-0}"
test_case="${2:-both}"
mode="${3:-graph}"
batch="${4:-64}"
history="${5:-131072}"
if [[ "$mode" != graph && "$mode" != eager ]] || (( $# > 5 )); then
    echo 'Usage: bash scripts/qsmla_series.sh [device] [both|full|r4|long2] [graph|eager] [batch] [history]'
    exit 2
fi
parent="results/series-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p results
mkdir "$parent"
echo "Series: $parent"
trap 'rc=$?; echo "$rc" > "$parent/status"' EXIT
build=npu
for seed in 1024 1025 1026; do
    MEGA_RESULTS_PARENT="$parent/$seed" bash scripts/qsmla.sh "$build" --device "$device" \
        --case "$test_case" --mode "$mode" --batch "$batch" --history "$history" \
        --seed "$seed" --samples 30 --warmup 10 --burst 1
    build=reuse
done
reports=("$parent"/*/qsmla-*/report.json)
[[ ${#reports[@]} == 3 ]]
python plans/qsmla_report.py --mode "$mode" "${reports[@]}" | tee "$parent/summary.json"
