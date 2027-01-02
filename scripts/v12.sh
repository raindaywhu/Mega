#!/usr/bin/env bash
# Resolve the same policy table used by the static plan and receipt verifier.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m rsi.v12 "$@"
