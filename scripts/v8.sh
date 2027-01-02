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
if [[ -z ${MEGA_V12_PROFILE:-} ]]; then
    export MEGA_V12_WO=0 MEGA_V12_QA=0 MEGA_V12_LEAD=0
fi
if [[ -z ${MEGA_V11_PROFILE:-} ]]; then
    export MEGA_V11_HC=0 MEGA_V11_QKV=0 MEGA_V11_WV=0
fi
if [[ -n ${MEGA_V10_PROFILE:-} ]]; then
    [[ $MEGA_V10_PROFILE =~ ^(v9|q|heads|sf|wv|out|full|wide|single|lean)$ ]] || exit 2
    label=v10-$MEGA_V10_PROFILE
    if [[ -n ${MEGA_V11_PROFILE:-} ]]; then
        [[ $MEGA_V11_PROFILE =~ ^(lean|hc|rows|qkv|split|dma|wv|merged|balanced|fine|m32)$ ]] || exit 2
        label=v11-$MEGA_V11_PROFILE
        if [[ -n ${MEGA_V12_PROFILE:-} ]]; then
            [[ $MEGA_V12_PROFILE =~ ^[a-z0-9]+$ ]] || exit 2
            label=v12-$MEGA_V12_PROFILE
        fi
    fi
elif [[ -z ${MEGA_V9_PROFILE:-} ]]; then
    export MEGA_V9_SYNC=0 MEGA_V9_PEAKS=0 MEGA_V9_AHEAD=0 MEGA_V9_WINDOW=0
else
    [[ $MEGA_V9_PROFILE =~ ^(grid|directed|gate|pod|peaks|ahead|full)$ ]] || exit 2
    label=v9-$MEGA_V9_PROFILE
fi
if [[ -z ${MEGA_V10_PROFILE:-} ]]; then
    export MEGA_V10_Q=0 MEGA_V10_W=0 MEGA_V10_HC=0 MEGA_V10_SAMPLES=0
fi
if [[ ${MEGA_TPOT41_B64:-0} == 1 ]]; then
    [[ -z ${MEGA_V10_ABBA:-} && ${MEGA_V10_SAMPLES:-0} == 0 ]] || exit 2
    [[ ( $label == v9-grid || $label == v12-pipe ) && -n ${MEGA_TPOT41_SRC:-} ]] || {
        echo 'TPOT41 requires v9 grid or v12 pipe and a pinned local source tree' >&2
        exit 2
    }
    label=tpot41-b64-$label
elif [[ ${MEGA_TPOT41_B64:-0} != 0 ]]; then
    exit 2
fi
log=$(mktemp -d "results/$label-$mode-XXXXXXXX")
echo "Output $log"
exec > >(tee "$log/output.log") 2>&1
echo "$label sync=$MEGA_V9_SYNC peaks=$MEGA_V9_PEAKS ahead=$MEGA_V9_AHEAD window=$MEGA_V9_WINDOW"
git rev-parse HEAD | tee "$log/commit"
git status --short
python3 rsi/upstream.py audit
if [[ -n ${MEGA_V10_PROFILE:-} ]]; then
    if [[ -n ${MEGA_V12_PROFILE:-} ]]; then
        python3 rsi/mpmd.py mega/target40/mpmd.json "v12-$MEGA_V12_PROFILE"
    elif [[ -n ${MEGA_V11_PROFILE:-} ]]; then
        python3 rsi/mpmd.py mega/target40/mpmd.json "v11-$MEGA_V11_PROFILE"
    else
        python3 rsi/mpmd.py mega/target40/mpmd.json "$MEGA_V10_PROFILE"
    fi
else
    python3 rsi/mpmd.py mega/target40/mpmd.json > /dev/null
fi
python3 rsi/device.py --build-backbone --build-pod
sha256sum build/backbone40.so build/pod_ep8.so
if [[ $mode != build ]]; then
    # Always launch all eight ranks together. Never retry an ambiguous collective.
    timeout --kill-after=30s 1800s torchrun --standalone --nnodes=1 --nproc-per-node=8 \
        -m mega.check_backbone "$mode" "$log"
    python3 -m rsi.backbone_receipt "$mode" "$log"
    if [[ -n ${MEGA_V10_ABBA:-} && $MEGA_V10_SAMPLES != 0 ]]; then
        printf '%s\n' "$log" >>"$MEGA_V10_ABBA/runs"
    fi
fi
