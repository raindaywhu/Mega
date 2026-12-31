#!/usr/bin/env bash
# Fail closed on compiler, launch, timeout or numerical errors.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-npu}"
if (( $# )); then shift; fi
out="results/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$out"
echo "Report directory: $out"
exec > >(tee "$out/run.log") 2>&1
trap 'rc=$?; echo "exit_code=$rc"; echo "$rc" > "$out/status"' EXIT
python plans/generate.py --check
bash scripts/build.sh "$mode"
case "$mode" in
  host) extra=(--host-test) ;;
  npu) extra=() ;;
  *) exit 2 ;;
esac
timeout -k 15s 900s python -u -m mega.verify "${extra[@]}" "$@" --output "$out/report.json"
