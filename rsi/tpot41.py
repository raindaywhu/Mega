"""Generate the B64 target-only port from a pinned, local TPOT41 source tree."""

import hashlib
from pathlib import Path

REVISION = "cb359e13139aff5140347babd84ad809746020c3"
TARGET = "fused_target_40l.asc"
SUPER = "super_target_pair_b.asc"
LOCK = {
    TARGET: "078ecf12a98cbd91dbec0023fe2efe8734508a0cf1c511691dc0d6a823764fd9",
    SUPER: "0e37bdf887fecedb20582f6227510dd83425f3945362c5857d56ea4c569fa931",
}


def generate(root: Path, out: Path):
    # No upstream Python imports, build scripts, git or network. Validate both
    # files before writing any fragment. Never compile an unpinned revision.
    sources = {}
    for name, digest in LOCK.items():
        data = (root / "csrc" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"TPOT41 {name} must match {REVISION}")
        sources[name] = data.decode("utf-8").splitlines()

    def lines(start, end, name=TARGET):
        return (
            f"// yanghaomai/tpot41@{REVISION} csrc/{name} L{start}-{end}\n"
            + "\n".join(sources[name][start - 1 : end])
            + "\n"
        )

    # Interleave LayerMeta with the corresponding Record to keep a single
    # relocatable allocation and preserve Mega's per-row ABI inspection.
    parts = {
        "metadata": f'#define MEGA_TPOT41_REVISION "{REVISION}"\n' + lines(35, 50),
        "body_begin": lines(857, 861)
        + lines(864, 864)
        + lines(866, 868).replace("meta[li].", "frames[li].meta."),
        "normal": lines(884, 884),
        "indexed": lines(1006, 1007).replace("meta[li].", "frames[li].meta."),
        "body_end": lines(1301, 1311),
        "kernel": lines(83, 83, SUPER).replace("ag_super_target_40l_pair_b_k", "decode40"),
        "outputs": lines(98, 102, SUPER),
        "drain": lines(132, 133, SUPER),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, text in parts.items():
        (out / f"{name}.inc").write_text(text, encoding="utf-8")


def check_policy(schedule, tiles, inner, pipeline):
    """Admit only the two independently replayed B64 configurations."""
    for label, values in (
        ("grid", ((0, 0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0))),
        ("pipe", ((3, 1, 1, 1), (1, 64, 1), (1, 1, 1), (2, 1, 4))),
    ):
        names = (
            ("sync", "peaks", "ahead", "window"),
            ("q", "w", "hc"),
            ("hc", "qkv", "wv"),
            ("wo", "qa", "lead"),
        )
        if all(
            given == dict(zip(keys, row, strict=True))
            for given, keys, row in zip((schedule, tiles, inner, pipeline), names, values, strict=True)
        ):
            return label
    raise ValueError("TPOT41 requires exact v9-grid or v12-pipe")


def loaded_revision(lib, expected):
    import ctypes

    marker = getattr(lib, "mega_tpot41_revision", None)
    if expected not in ("0", "1") or (marker is not None) != (expected == "1"):
        raise ValueError("TPOT41 target does not match the loaded binary")
    if marker is not None:
        marker.restype = ctypes.c_char_p
        if marker() != REVISION.encode("ascii"):
            raise ValueError("unexpected TPOT41 target revision")
        return REVISION
    return None
