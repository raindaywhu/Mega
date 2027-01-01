"""Simulated paired measurements for loop state tests, not a hardware benchmark."""

import json
import sys
from pathlib import Path


def value(location):
    f = Path(location) / "trial.txt"
    return float(f.read_text()) if f.is_file() else 100


a, b = value(sys.argv[4]), value(sys.argv[1])
print(
    "GATE_RESULT="
    + json.dumps(
        dict(
            passed=True,
            evidence="simulated only",
            baseline=a,
            candidate=b,
            guards_passed=True,
            paired_significant=True,
        )
    )
)
