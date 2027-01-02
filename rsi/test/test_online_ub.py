"""The host selector and dynamic UB arithmetic can be checked without CANN."""

import subprocess
from pathlib import Path


def test_online_ub(tmp_path):
    root = Path(__file__).resolve().parents[2]
    exe = tmp_path / "online_ub"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Icsrc",
            "tests/host/online_ub.cpp",
            "-o",
            str(exe),
        ],
        cwd=root,
        check=True,
    )

    def probe(tail, available, code):
        result = subprocess.run([str(exe), str(tail), str(available)], text=True, capture_output=True)
        assert result.returncode == code, result.stderr
        return result.stdout

    fields = probe(215296, 262144, 0).split()
    assert fields[0] == "HOST_ONLY"
    size, end, margin = (int(field.split("=")[1]) for field in fields[1:])
    assert size > 0 and end == 215296 + size and margin == 262144 - end
    assert "margin=0" in probe(215296, end, 0)
    assert "margin=-1" in probe(215296, end - 1, 1)
    assert "margin=-" in probe(4294967040, 4294967295, 1)
    for tail, available in ((1, end), (-1, end), (0, 0), (0, "224192x")):
        assert not probe(tail, available, 2)
