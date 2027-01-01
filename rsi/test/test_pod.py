"""Public POD source, host ABI and CPU checks. No simulated board results."""

import ctypes as ct
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mega.check_pod import expected_counts, library, route
from mega.pod import expert_inputs, native_weights, pack_expert_a4
from rsi import device, remote, upstream, upstream_check

ROOT = Path(__file__).resolve().parents[2]


def test_nibble_order_scales_ties():
    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    x[0, :10] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -6.0, 7.25, -0.0])
    x[0, 32] = 7.28125
    out = expert_inputs(x)
    assert out["y_fp4"].view(torch.uint8)[0, :5].tolist() == [0xA0, 0xC2, 0xE4, 0xF6, 0x07]
    assert out["y_routed_sf"].view(torch.uint8).tolist() == [[127, 128, 0, 0]]
    assert out["y_fp8_routed_sf"].data_ptr() != out["y_routed_sf"].data_ptr()
    with pytest.raises(ValueError):
        pack_expert_a4(x.float())
    with pytest.raises(ValueError):
        pack_expert_a4(x.fill_(float("inf")))


def test_native_weight_contract():
    def pair(n, k):
        return torch.zeros(2, n, k // 2, dtype=torch.int8), torch.zeros(2, n, k // 64, dtype=torch.int16)

    up, down = pair(512, 256), pair(256, 256)
    up[0][1, 256, 32] = 79
    up[1][1, 256, 1] = 99
    w, sf = native_weights(up, down)[0]
    assert w.reshape(2, 2, 4, 256, 32)[1, 0, 1, 128, 0] == 79
    assert sf[1, 0, 1, 128] == 99
    with pytest.raises(ValueError):
        native_weights((up[0], up[1].byte()), down)
    with pytest.raises(ValueError):
        native_weights(*native_weights(up, down))


def test_hot_rank_receives_without_local_rows():
    for case in range(3):
        counts = torch.cat([expected_counts(rank, case) for rank in range(8)])
        assert counts.sum() == sum(route(rank, case).numel() for rank in range(8))
        if case == 1:
            assert not len(route(0, case)) and counts[:6].tolist() == [448] * 6
            assert not counts[6:].any()
        else:
            assert counts.tolist() == [8] * 384


def test_a8_cannot_satisfy_a4():
    files = {"csrc/target40.asc": "mega_moe_impl_stage<8>(); mega_mhc_kernel_stage(h);"}
    for key in ("ep", "hc_a4"):
        with pytest.raises(ValueError, match=key):
            device.audit_calls(files, dict(reuse=[key]))


def test_hc_alone_does_not_count_as_ep():
    adapter = "csrc/target40/ep8_w4a4.hpp"
    files = {
        adapter: (ROOT / adapter).read_text(),
        "csrc/target40.asc": '#include "target40/ep8_w4a4.hpp"\nhc_expert_b64(h);',
    }
    assert device.audit_calls(files, dict(reuse=["hc_a4"]))
    with pytest.raises(ValueError, match="ep"):
        device.audit_calls(files, dict(reuse=["ep"]))
    files["csrc/target40.asc"] += "ep8_w4a4<false>(out);"
    assert device.audit_calls(files, dict(reuse=["ep"]))


def test_visible_wheel_drift(tmp_path):
    file = Path("deep_gemm_pod/include/deep_gemm/mega_moe.hpp")
    (tmp_path / file).parent.mkdir(parents=True)
    (tmp_path / file).write_text("v1")
    dist = SimpleNamespace(files=[file], locate_file=lambda f: tmp_path / f)
    key = "include/deep_gemm/mega_moe.hpp"
    manifest = {"pins": upstream.PINS, "pod_headers": {key: upstream.digest("v1"), "absent": "x"}}
    r = remote.pod_comparison(dist, manifest)
    assert r["matched"] == 1 and r["differences"] == {"absent": "missing"}
    (tmp_path / file).write_text("v2")
    r = remote.pod_comparison(dist, manifest)
    assert r["matched"] == 0 and r["differences"][key] == upstream.digest("v2")


@pytest.fixture(scope="module")
def bank():
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("run python3 rsi/upstream.py sync for source checks")
    return upstream.read_bundle(upstream.DEFAULT)


def test_locked_expert_cases(bank):
    assert len(list(upstream_check.pod_checks(bank))) == 3


def test_pod_stage_selection(bank):
    pkg = device.package(bank)
    f = pkg["files"]
    m = json.loads(f["manifest.json"])
    assert len(m["pod_headers"]) == 22
    a4 = f["include/deep_gemm_pod/mega_moe.hpp"]
    assert "#define MEGA_POD_NATIVE_A4 1" in a4 and "#define MEGA_POD_COMBINE_URMA 0" in a4
    assert "mega_moe_a4_stage(" in a4 and "mega_moe_impl_stage(" in f["include/deep_gemm/mega_moe.hpp"]
    assert "mega_mhc_dual_stage(" in f["include/deep_gemm_pod/mega_mhc.hpp"]
    for path, text in f.items():
        if path.startswith("include/deep_gemm_pod/"):
            assert "deep_gemm::" not in text and "<deep_gemm/" not in text


def test_standalone_host_abi(tmp_path, bank):
    # Parse real host descriptors. Replace only the NPU launch with a call recorder.
    device.stage(device.package(bank), tmp_path / "reuse", False)
    src = (ROOT / "csrc/pod_ep8.asc").read_text()
    assert src.count("<<<") == 1
    body = src[src.index('extern "C"') :].replace("<<<32, 0, stream>>>", "")
    shim = r"""
#include "target40/pod_layout.hpp"
#include <cassert>
using bfloat16_t=uint16_t;
using aclrtStream=void*;
enum class aclrtLastErrLevel { ACL_RT_THREAD_LEVEL };
int aclrtGetLastError(aclrtLastErrLevel) { return 0; }
namespace mega::v41 {
void native_ep8_b64(uint16_t* y, int32_t* stats, pod::layout::Weights w, pod::layout::SymBuffer s, unsigned rows) {
    auto base = reinterpret_cast<uintptr_t>(y);
    assert(s.rank_idx==3 && rows==0 && s.base==base+64);
    assert(reinterpret_cast<uintptr_t>(stats)==base+32 && reinterpret_cast<uintptr_t>(s.offsets)==base+96);
    assert(reinterpret_cast<uintptr_t>(w.l1.data)==base+128);
    assert(reinterpret_cast<uintptr_t>(w.shared_l2.sf)==base+352);
}
}
"""
    cpp = tmp_path / "abi.cpp"
    cpp.write_text(shim + body)
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-shared",
            "-fPIC",
            "-Ireuse/include",
            "-I" + str(ROOT / "csrc"),
            "abi.cpp",
            "-o",
            "pod.so",
        ],
        cwd=tmp_path,
        check=True,
    )
    lib = library(tmp_path / "pod.so")
    ptrs = (ct.c_void_p * 12)(*(0x10000 + 32 * i for i in range(12)))
    assert lib.mega_pod_ep8(ptrs, 12, 3, 0, None) == 0
    assert lib.mega_pod_ep8(ptrs, 12, 8, 64, None) != 0
    assert lib.mega_pod_ep8(ptrs, 12, 3, 65, None) != 0
    assert lib.mega_pod_layout((ct.c_uint64 * 10)(299892736), 10) == 2
