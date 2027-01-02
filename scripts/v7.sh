#!/usr/bin/env bash
# Run in a clean, pinned Mega checkout with CANN loaded and a verified bank.
# Coordinate with the RSI worker using the same advisory locks.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" TASK_QUEUE_ENABLE=0
mode=${1:-}
case "$mode" in
  single) [[ $# == 2 && $2 =~ ^[0-9]+$ ]] || { echo "single needs the assigned device ID" >&2; exit 2; }
          ids=("$((10#$2))") ;;
  ep8) [[ $# == 1 ]] || { echo "ep8 uses the reserved local ranks 0..7" >&2; exit 2; }
       ids=(0 1 2 3 4 5 6 7) ;;
  *) echo "Usage: bash scripts/v7.sh single DEVICE | ep8" >&2; exit 2 ;;
esac
mkdir -p "$HOME/.cache/mega-rsi"
for id in "${ids[@]}"; do
    exec {fd}>>"$HOME/.cache/mega-rsi/device-$id.lock"
    flock -n "$fd" || { echo "RSI device $id busy" >&2; exit 3; }
done
mkdir -p results
log=$(mktemp -d "results/v7-$mode-XXXXXXXX")
echo "Output $log"
exec > >(tee "$log/output.log") 2>&1
git rev-parse HEAD
git status --short
python3 rsi/upstream.py audit
python3 rsi/mpmd.py mega/target40/mpmd.json
if [[ $mode == single ]]; then
    python3 rsi/device.py --build --build-select
    sha256sum build/target40.so build/select_probe.so
    python3 -m mega.check_reuse --device "$2"
    python3 -m rsi.l2_l3 "$2" 804 l2_l3_kv
    python3 -m rsi.l2_l3 "$2" 804 l2_l3_attn
    python3 tests/target40/v7.py "$2"
    python3 -m mega.bench_v7 --device "$2" --select --rows 512 4096 65536
else
    python3 rsi/device.py --build-pod --build-chain
    sha256sum build/pod_ep8.so build/chain_ep8.so
    # No automatic retry of a failed or timed out collective.
    for module in mega.check_pod mega.check_chain; do
        timeout --kill-after=30s 1200s torchrun --standalone --nnodes=1 --nproc-per-node=8 -m "$module"
    done
fi
