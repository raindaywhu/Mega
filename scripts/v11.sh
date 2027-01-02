#!/usr/bin/env bash
# One complete rank group at a time. Use the same v10 lean outer policy
# except for the explicit v10 M32 weight-traffic control.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
name=${2:-balanced}
control=${3:-lean}
profiles=(lean hc rows qkv split dma wv merged balanced fine m32)
if [[ $# -lt 1 || $# -gt 3 || ! $mode =~ ^(build|ep8|golden|bench|abba)$ || ($# -gt 2 && $mode != abba) ]]; then
    echo 'Usage: bash scripts/v11.sh build|ep8|golden|bench|abba [name|matrix] [ABBA control]' >&2
    exit 2
fi
if [[ $name == matrix && $mode != abba ]]; then
    for p in "${profiles[@]}"; do bash scripts/v11.sh "$mode" "$p"; done
    exit 0
fi
function check_profile() {
    local p
    for p in "${profiles[@]}"; do [[ $1 != "$p" ]] || return 0; done
    echo "Unrecognized v11 profile $1" >&2
    return 2
}
check_profile "$name"
if [[ $mode == abba ]]; then
    check_profile "$control"
    [[ $name != "$control" ]] || exit 2
    mkdir -p results
    folder=$(mktemp -d results/v11-abba-XXXXXXXX)
    echo "ABBA directory $folder"
    for p in "$control" "$name" "$name" "$control"; do
        MEGA_V10_ABBA="$folder" bash scripts/v11.sh bench "$p"
    done
    python3 -m rsi.v10_abba "$folder" "$name" "$control"
    exit 0
fi
outer=lean
case "$name" in
    lean)     policy=000 ;;
    hc)       policy=100 ;;
    rows)     policy=200 ;;
    qkv)      policy=010 ;;
    split)    policy=020 ;;
    dma)      policy=002 ;;
    wv)       policy=001 ;;
    merged)   policy=110 ;;
    balanced) policy=111 ;;
    fine)     policy=221 ;;
    m32)      policy=000 outer=full ;;
esac
export MEGA_V11_PROFILE=$name MEGA_V11_HC=${policy:0:1} MEGA_V11_QKV=${policy:1:1} MEGA_V11_WV=${policy:2:1}
if [[ $mode == bench ]]; then export MEGA_V10_SAMPLES=${MEGA_V11_SAMPLES:-20}; fi
exec bash scripts/v10.sh "$mode" "$outer"
