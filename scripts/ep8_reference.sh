#!/usr/bin/env bash
# Manual only, inside an existing exclusive EP8 allocation. No build or retry.
set -euo pipefail
if [[ $# != 3 || $1 != /* || ! -f $1 || ! $2 =~ ^[0-9a-f]{64}$ || ! $3 =~ ^[1-9][0-9]{0,3}$ ]]; then
    echo 'Usage: bash scripts/ep8_reference.sh ABSOLUTE_POD_SO EXPECTED_SHA256 SECONDS' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" TASK_QUEUE_ENABLE=0
[[ $(sha256sum <"$1" | cut -d' ' -f1) == "$2" ]] || { echo 'POD binary mismatch' >&2; exit 2; }
mkdir -p "$HOME/.cache/mega-rsi"
for id in {0..7}; do
    exec {fd}>>"$HOME/.cache/mega-rsi/device-$id.lock"
    flock -n "$fd" || { echo 'EP8 group busy' >&2; exit 3; }
done
mkdir -p results
log=$(mktemp -d results/pod-reference-XXXXXXXX)
echo "Output $log"
exec > >(tee "$log/output.log") 2>&1
git rev-parse HEAD | tee "$log/commit"
timeout --kill-after=30s "$3" torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
    -m rsi.ep8_pair "$1" "$2"
