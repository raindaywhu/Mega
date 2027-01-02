"""Offline dav-3510 preflight for literal asc_sync_inter_arrive(PIPE_S, ...) calls.

Scan a candidate checkout without importing it. Includes inactive branches. Macro
expansion, operand aliases, cross-pipe ordering and the binary need separate checks.
"""

import argparse
import re
from pathlib import Path

# Keep source line numbers while ignoring examples in comments and strings.
NONCODE = re.compile(
    r'//[^\n]*(?:\n|$)|/\*.*?\*/|R"(?P<tag>[^()\s]{0,16})\(.*?\)(?P=tag)"'
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])' """,
    re.S | re.X,
)
ARRIVE = re.compile(r"\basc_sync_inter_arrive\s*\(")
SCALAR = re.compile(r"\s*(?:\(\s*)*PIPE_S\b")
SUFFIXES = {".asc", ".inc", ".hpp", ".h", ".cpp", ".cc", ".cuh", ".hxx"}


def inspect_source(source):
    """Return (number of direct arrives, lines starting unsupported scalar arrives)."""
    # C++ joins escaped lines before recognizing // comments or identifiers.
    parts = re.split(r"\\\r?\n", source)
    code = "".join(parts)
    continued = []
    offset = 0
    for part in parts[:-1]:
        offset += len(part)
        continued.append(offset)
    code = NONCODE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), code)
    calls = list(ARRIVE.finditer(code))
    return len(calls), [
        1 + code.count("\n", 0, m.start()) + sum(pos <= m.start() for pos in continued)
        for m in calls
        if SCALAR.match(code, m.end())
    ]


def inspect_tree(root, generated=False):
    folders = [Path("csrc")]
    for file in ("backbone40.asc", "target40/v9_sync.hpp", "target40/flash_wo.hpp"):
        if not (root / "csrc" / file).is_file():
            raise ValueError(f"missing csrc/{file}")
    if generated:
        folders.extend(Path("build/reuse/include") / name for name in ("deep_gemm", "deep_gemm_pod"))
    errors = []
    total = 0
    for folder in folders:
        base = root / folder
        if not base.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"unexpected link at {folder}")
        if folder.name != "csrc" and not (base / "mega_moe.hpp").is_file():
            raise ValueError(f"missing {folder / 'mega_moe.hpp'}")
        count = 0
        for path in sorted(base.rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
                raise ValueError(f"unexpected link under {folder}")
            calls, lines = inspect_source(path.read_text(encoding="utf-8"))
            count += calls
            errors.extend(f"{path.relative_to(root).as_posix()}:{n}" for n in lines)
        if not count:
            raise ValueError(f"no direct inter-arrive calls found under {folder}, verify coverage")
        total += count
    return total, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="candidate Mega checkout")
    parser.add_argument(
        "--generated", action="store_true", help="also scan generated DeepGEMM and POD headers"
    )
    args = parser.parse_args()
    try:
        count, errors = inspect_tree(args.root, args.generated)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for site in errors:
        print(f"{site}: dav-3510 forbids PIPE_S for inter-arrive (inter-wait is separate)")
    print(f"direct inter-arrive sites={count}, unsupported PIPE_S={len(errors)}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
