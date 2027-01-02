#!/usr/bin/env bash
# One profile per isolated build. The shared runner takes all eight device
# locks for each EP8 run. A failed stage stops the matrix immediately.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
profile=${2:-full}
if [[ $# -lt 1 || $# -gt 2 || ! $mode =~ ^(build|ep8|golden)$ ]]; then
    echo 'Usage: bash scripts/v9.sh build|ep8|golden [grid|directed|gate|pod|peaks|ahead|full|matrix]' >&2
    exit 2
fi
if [[ ${MEGA_TPOT41_B64:-0} == 1 && $profile != grid ]]; then
    echo 'TPOT41 requires the single grid profile in v9' >&2
    exit 2
fi
case "$profile" in
    grid)     policy=0000 ;;
    directed) policy=1000 ;;
    gate)     policy=2000 ;;
    pod)      policy=3000 ;;
    peaks)    policy=3100 ;;
    ahead)    policy=3110 ;;
    full)     policy=3111 ;;
    matrix)
        for variant in grid directed gate pod peaks ahead full; do
            bash scripts/v9.sh "$mode" "$variant"
        done
        exit 0 ;;
    *) echo "Invalid v9 profile $profile" >&2; exit 2 ;;
esac
export MEGA_V9_PROFILE=$profile MEGA_V9_SYNC=${policy:0:1} MEGA_V9_PEAKS=${policy:1:1}
export MEGA_V9_AHEAD=${policy:2:1} MEGA_V9_WINDOW=${policy:3:1}
exec bash scripts/v8.sh "$mode"
