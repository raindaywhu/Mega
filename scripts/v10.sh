#!/usr/bin/env bash
# The sequencer owns no device locks. Each child takes all eight locks and
# must return a complete receipt before the next experiment can start.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
profile=${2:-full}
if [[ $# -lt 1 || $# -gt 2 || ! $mode =~ ^(build|ep8|golden|bench|abba)$ ]]; then
    echo 'Usage: bash scripts/v10.sh build|ep8|golden|bench|abba [v9|q|heads|sf|wv|out|full|wide|single|lean|matrix]' >&2
    exit 2
fi
if [[ $profile == matrix ]]; then
    [[ $mode != abba ]] || exit 2
    for variant in v9 q heads sf wv out full wide single lean; do
        bash scripts/v10.sh "$mode" "$variant"
    done
    exit 0
fi
case "$profile" in
    v9)     q=0 w=0  hc=0 ;;
    q)      q=1 w=0  hc=0 ;;
    heads)  q=2 w=0  hc=0 ;;
    sf)     q=2 w=64 hc=0 ;;
    wv)     q=2 w=32 hc=0 ;;
    out)    q=2 w=32 hc=1 ;;
    full)   q=2 w=32 hc=2 ;;
    wide)   q=2 w=64 hc=2 ;;
    single) q=1 w=32 hc=2 ;;
    lean)   q=1 w=64 hc=1 ;;
    *) echo "Invalid v10 profile $profile" >&2; exit 2 ;;
esac
if [[ $mode == abba ]]; then
    [[ $profile != v9 ]] || exit 2
    mkdir -p results
    folder=$(mktemp -d results/v10-abba-XXXXXXXX)
    for variant in v9 "$profile" "$profile" v9; do
        MEGA_V10_ABBA="$folder" bash scripts/v10.sh bench "$variant"
    done
    python3 -m rsi.v10_abba "$folder" "$profile"
    exit 0
fi
export MEGA_V10_Q=$q MEGA_V10_W=$w MEGA_V10_HC=$hc MEGA_V10_PROFILE=$profile
export MEGA_V9_SYNC=3 MEGA_V9_PEAKS=1 MEGA_V9_AHEAD=1 MEGA_V9_WINDOW=1
if [[ $mode == bench ]]; then
    export MEGA_V10_SAMPLES=${MEGA_V10_SAMPLES:-20}
    [[ $MEGA_V10_SAMPLES =~ ^[1-9][0-9]?$ ]] || exit 2
    mode=ep8
else
    export MEGA_V10_SAMPLES=0
fi
exec bash scripts/v8.sh "$mode"
