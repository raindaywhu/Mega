#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
case "${1:-npu}" in
  host)
    g++ -std=c++17 -O2 -Wall -Wextra -Werror -fPIC -shared -pthread -fno-strict-aliasing \
        -Itests/host tests/host/runner.cpp -o build/host.tmp.so
    mv build/host.tmp.so build/host.so
    ;;
  target40)
    shift
    python3 rsi/device.py --build "$@"
    ;;
  npu)
    root="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}"
    if [[ -z "$root" || ! -x "$root/bin/bisheng" ]]; then
        echo 'Source your CANN set_env.sh first (expected $ASCEND_HOME_PATH/bin/bisheng).' >&2
        exit 2
    fi
    includes=()
    for dir in include include/ascendc asc/include asc "$(uname -m)-linux/asc/include" \
               "$(uname -m)-linux/asc" "$(uname -m)-linux/include"; do
        if [[ -d "$root/$dir" ]]; then includes+=("-I$root/$dir"); fi
    done
    "$root/bin/bisheng" --version
    "$root/bin/bisheng" -std=c++17 -O2 -shared -fPIC --npu-arch=dav-3510 -DASCENDC_DUMP=0 \
        "${includes[@]}" csrc/dual_bank.asc -L"$root/lib64" -lascendcl -o build/mega.tmp.so
    mv build/mega.tmp.so build/mega.so
    ;;
  *) echo "usage: bash scripts/build.sh [npu|host|target40]" >&2; exit 2 ;;
esac
