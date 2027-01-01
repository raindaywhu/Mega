#!/usr/bin/env bash
# Build once for multi-seed A/B using the same binary. No silent backend substitution.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-npu}"
if (( $# )); then shift; fi
out="results/qsmla-$(date -u +%Y%m%dT%H%M%SZ)-$$"
if [[ -n "${MEGA_RESULTS_PARENT:-}" ]]; then
    out="${MEGA_RESULTS_PARENT}/${out#results/}"
fi
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
trap 'rc=$?; echo "exit_code=$rc"; echo "$rc" > "$out/status"' EXIT
echo "Report directory: $out"
printf 'args '; printf '%q ' "$mode" "$@"; echo
git rev-parse --verify HEAD 2>/dev/null || echo 'unversioned checkout'
python plans/generate.py --check
export TASK_QUEUE_ENABLE=0
root="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}"
if [[ -n "$root" && -r "$root/version.info" && -z "${MEGA_CANN_VERSION:-}" ]]; then
    MEGA_CANN_VERSION=$(head -n 1 "$root/version.info")
    export MEGA_CANN_VERSION
fi
extra=()
case "$mode" in
  host) bash scripts/build.sh host; extra=(--host-test) ;;
  npu) bash scripts/build.sh npu ;;
  reuse)
    if [[ ! -s build/mega.so ]] || [[ -n "$(find csrc -type f -newer build/mega.so -print -quit)" ]]; then
        echo 'Missing or stale build/mega.so. Rebuild with scripts/qsmla.sh npu.'
        exit 2
    fi ;;
  native) extra=(--native-only) ;;
  *) echo "usage: bash scripts/qsmla.sh host|npu|reuse|native [options]"; exit 2 ;;
esac
timeout -k 15s 1800s python -u -m mega.compare_qsmla "${extra[@]}" "$@" --output "$out/report.json"
