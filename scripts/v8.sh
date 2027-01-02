#!/usr/bin/env bash
# Run only from a dedicated checkout with CANN and the locked source bank.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" TASK_QUEUE_ENABLE=0
mode=${1:-}
[[ $# == 1 && ( $mode == build || $mode == ep8 || $mode == golden ) ]] || {
    echo 'Usage: bash scripts/v8.sh build | ep8 | golden' >&2
    exit 2
}
if [[ $mode == golden ]]; then
    : "${MEGA_CASE_DIR:?Provide a local directory with rank0.pt through rank7.pt}"
fi
mkdir -p results "$HOME/.cache/mega-rsi"
if [[ $mode != build ]]; then
    for id in {0..7}; do
        exec {fd}>>"$HOME/.cache/mega-rsi/device-$id.lock"
        flock -n "$fd" || { echo "RSI device $id busy" >&2; exit 3; }
    done
fi
# Direct v8 invocation retains the all-grid control.
label=v8
if [[ -z ${MEGA_V9_PROFILE:-} ]]; then
    export MEGA_V9_SYNC=0 MEGA_V9_PEAKS=0 MEGA_V9_AHEAD=0 MEGA_V9_WINDOW=0
else
    [[ $MEGA_V9_PROFILE =~ ^(grid|directed|gate|pod|peaks|ahead|full)$ ]] || exit 2
    label=v9-$MEGA_V9_PROFILE
fi
log=$(mktemp -d "results/$label-$mode-XXXXXXXX")
echo "Output $log"
exec > >(tee "$log/output.log") 2>&1
echo "$label sync=$MEGA_V9_SYNC peaks=$MEGA_V9_PEAKS ahead=$MEGA_V9_AHEAD window=$MEGA_V9_WINDOW"
git rev-parse HEAD
git status --short
python3 rsi/upstream.py audit
python3 rsi/mpmd.py mega/target40/mpmd.json
python3 rsi/device.py --build-backbone --build-pod
sha256sum build/backbone40.so build/pod_ep8.so
if [[ $mode != build ]]; then
    # Always launch all eight ranks together. Never retry an ambiguous collective.
    timeout --kill-after=30s 1800s torchrun --standalone --nnodes=1 --nproc-per-node=8 \
        -m mega.check_backbone "$mode" "$log"
    python3 -m rsi.backbone_receipt "$mode" "$log"
fi
