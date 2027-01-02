#!/usr/bin/env bash
# Invoke this file from the candidate root. Never build or change the candidate.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
tool="$root/tools/mega_weight_step.py"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${MEGA_CASE_DIR:?local trusted EP8 snapshot required}"
if [[ ${1:-} == check && $# == 1 ]]; then
    exec python3 "$tool" check
fi
if [[ $# == 3 && $1 == advance && -d $3 ]]; then
    tool="$root/tools/mega_advance_replay.py"
    extra=(--next-case "$3")
elif [[ $# == 3 && $1 == time && $3 =~ ^[1-9][0-9]?$ ]]; then
    extra=(--samples "$3")
else
    echo 'Usage: bash scripts/weight_step.sh check | time GOLDEN_RUN SAMPLES | advance GOLDEN_RUN NEXT_CASE' >&2
    exit 2
fi
[[ $(git rev-parse HEAD) == "$(cat "$2/commit")" ]] || { echo 'golden commit mismatch' >&2; exit 2; }
export TASK_QUEUE_ENABLE=0
mkdir -p "$HOME/.cache/mega-rsi" results
for id in {0..7}; do
    exec {fd}>>"$HOME/.cache/mega-rsi/device-$id.lock"
    flock -n "$fd" || { echo "RSI device $id busy" >&2; exit 3; }
done
python3 "$root/rsi/check_inter_sync.py" --root "$PWD" --generated
python3 "$tool" check --golden "$2" "${extra[@]}"
out=$(mktemp -d results/weight-step-XXXXXXXX)
echo "Output $out"
git rev-parse HEAD >"$out/commit"
args=(--golden "$2" --folder "$out" "${extra[@]}")
timeout --kill-after=30s 1800s torchrun --standalone --nnodes=1 --nproc-per-node=8 \
    "$tool" worker "${args[@]}"
python3 "$tool" summary "${args[@]}"
