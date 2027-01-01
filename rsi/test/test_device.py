"""Offline checks for trusted staging, remote plumbing and the B64 ABI."""

import contextlib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mega import check_reuse
from mega.quant import unpack_rows
from rsi import device, upstream

ROOT = Path(__file__).resolve().parents[2]


def test_b64_reference_and_stale_negative():
    import torch

    lengths = torch.tensor(check_reuse.ROWS, dtype=torch.int32).repeat(8)
    data = check_reuse.fixture(lengths)
    assert len(data) == 20
    assert data[18].shape == (2, 64, 5120)
    assert all(t.is_contiguous() for t in data)
    assert (data[6].ge(0).sum(-1) == lengths).all()
    # Decode the physical rows independently and evaluate one query per token
    # directly, including the sink. Project using actual matrix entries.
    y = check_reuse.oracle(lengths, 2)
    wo_col = data[14].argmax(dim=-1).long()
    g = wo_col // 1024
    src = data[12][g, wo_col % 1024].argmax(dim=-1).long()
    lane = g * 4096 + src
    for b in (0, 1, 2, 6, 7, 63):
        win = unpack_rows(data[1].flatten(0, 1)[data[2][b].long()])
        for step in (0, 1):
            ids = data[6][step, b, : lengths[b]].long()
            cache = unpack_rows(data[5].flatten(0, 1)[ids]) if len(ids) else win[:0]
            kv = torch.cat((win, cache, torch.zeros(1, 512)))
            probs = torch.softmax(data[0][b].float() @ kv.T / 512**0.5, dim=1)
            ref = (probs @ kv).flatten()[lane]
            torch.testing.assert_close(y[step, b], ref, rtol=0.00005, atol=0.00005)
    assert check_reuse.compare(y.bfloat16(), y) < 0.01
    with pytest.raises(ValueError, match="pass,row,col"):
        check_reuse.compare(y[0:1].expand_as(y), y)
    with pytest.raises(ValueError, match="invalid"):
        check_reuse.compare(y * float("nan"), y)


def test_device_call_evidence_requires_implementation():
    gate = dict(reuse=["score"])
    files = {
        "csrc/target40.asc": '#include "target40/my.hpp"\n// paged_mqa_logits_impl_stage(a);',
        "csrc/target40/dead.hpp": "mqa_logits_core_impl();",
        "csrc/target40/my.hpp": "/* mqa_logits_core_impl(); */",
    }
    with pytest.raises(ValueError, match="score"):
        device.audit_calls(files, gate)
    files["csrc/target40/my.hpp"] = "void my_port(){}"
    files[device.PORTS] = '{"score":{"reason":"layout"}}'
    with pytest.raises(ValueError, match="incomplete"):
        device.audit_calls(files, gate)
    port = dict(
        reason="different KV format",
        source="src",
        file="csrc/target40/my.hpp",
        symbol="my_port",
        differential="fixture vs sorted columns",
    )
    files[device.PORTS] = json.dumps(dict(score=port))
    assert device.audit_calls(files, gate)["score"]["port"] == port
    files.pop(device.PORTS)
    files["csrc/target40/my.hpp"] = "paged_mqa_logits_impl_stage<false,32,128>(a);"
    assert device.audit_calls(files, gate)["score"]["sites"][0]["line"] == 1


def test_source_transform_rejects_drift():
    source = """__global__ __mix__(1, 2) void sample(Args) {
    asc_init();
    const auto& a = get_replicated_args<Args>();
    if (!a) return;
}"""
    out = device.dg_stage(source, "sample", "Args")
    assert "get_replicated_args" not in out and "asc_init();" not in out
    assert "sample_stage(const Args& layer_args)" in out and "return;" in out
    for changed in [source + source, source.replace("asc_init", "init"), source + "\nother<<<1>>>();"]:
        with pytest.raises(ValueError):
            device.dg_stage(changed, "sample", "Args")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux SSH runner")
def test_checked_transport_and_probe_independence(tmp_path, monkeypatch):
    from rsi import remote

    files = {name: "// fixture" for name in device.PROBES}
    pkg = dict(files=files, sha=device.fingerprint(files))
    with pytest.raises(ValueError, match="digest"):
        remote.unpack_device(tmp_path, dict(pkg, sha="false"))
    bad = {"../untrusted": "sample"}
    with pytest.raises(ValueError, match="path"):
        remote.unpack_device(tmp_path, dict(files=bad, sha=device.fingerprint(bad)))
    remote.unpack_device(tmp_path, pkg)
    assert not (tmp_path / "build/reuse/kv_probe.asc").stat().st_mode & 0o222
    monkeypatch.setattr(remote, "device_lock", lambda *_: True)
    monkeypatch.setattr(remote, "inventory", lambda: {})
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")

    def fake(args, cwd, timeout, limit=0):
        if args[0].endswith("bisheng"):
            assert "-std=c++20" in args and "-Ibuild/reuse/include" in args
            if "build/reuse/hc_gate_probe.asc" in args:
                return 1, "missing specialization"
            (cwd / args[-1]).write_bytes(b"fixture")
            return 0, ""
        assert args[1:3] == ["-m", "mega.check_reuse"]
        return 0, 'REUSE_RESULT={"cases":[1,2,3],"negative_control":true}'

    monkeypatch.setattr(remote, "call", fake)
    with contextlib.ExitStack() as stack:
        r = remote.preflight({"device": 2}, tmp_path, tmp_path, stack)
    assert r["status"] == "EDGE_PASS" and r["model_verified"] is False
    assert r["builds"]["build/reuse/hc_gate_probe.asc"]["status"] == "NPU_BUILD_FAIL"
    assert r["builds"]["csrc/target40.asc"]["binary_sha256"] == hashlib.sha256(b"fixture").hexdigest()


@pytest.fixture
def package():
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("optional real-source integration, run python3 rsi/upstream.py sync")
    return device.package(upstream.read_bundle(upstream.DEFAULT))


def test_locked_extraction_and_layout(package, tmp_path):
    out = tmp_path / "reuse"
    device.stage(package, out, True)
    device.stage(package, out, False)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["pins"] == upstream.PINS
    assert (
        sum(i["adapted"] for i in manifest["entries"].values() if not i["source"].startswith("pod/")) == 9
    )
    for path, entry in manifest["entries"].items():
        text = (out / path).read_text()
        assert entry["original"] == upstream.HASHES[entry["source"]]
        assert upstream.digest(text) == entry["output"]
        assert "__global__" not in text and "<<<" not in text
    assert len(list(out.glob("*_probe.asc"))) == 7
    (out / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        device.stage(package, out, False)


def test_actual_host_launch_abi(package, tmp_path):
    # Parse real host descriptors from the selected upstream headers. Mock only
    # the runtime and launch syntax. No pretending g++ can compile device code.
    out = tmp_path / "reuse"
    device.stage(package, out, False)
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl_base_rt.h").write_text("using aclrtStream=void*;")
    src = (ROOT / "csrc/target40.asc").read_text()
    assert src.count("<<<") == 1
    body = src[src.index('extern "C"') :].replace("<<<32, 0, stream>>>", "")
    shim = r"""
#define FLASH_MLA_IS_BUILD_ON_ASCEND
#include "ascend_kernels/prefill/sparse/kernel.h"
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
#include <cassert>
enum class aclrtLastErrLevel { ACL_RT_THREAD_LEVEL };
int aclrtGetLastError(aclrtLastErrLevel) { return 0; }
struct FastDivMod { int d; FastDivMod(int d=0):d(d){} };
namespace mega::v41 {
using Wo=deep_gemm::mega_wo::WvOProjArgs;
struct Flash {
    using Params=ascend::prefill::sparse_fwd::ParamT<SparseAttnFwdMode::Decode,true>;
    struct AuxParams {FastDivMod page_block_size_fast_div_mod, extra_page_block_size_fast_div_mod;};
};
void decode_edge(Flash::Params p, Flash::AuxParams a, Wo w, unsigned passes) {
    assert(p.b==64 && p.s_q==1 && p.num_sm==32 && p.topk==128 && p.extra_topk==512);
    assert(p.stride_kv_block==128*528 && p.stride_extra_kv_block==64*288);
    assert(p.stride_out_sf_wv_group==4096 && p.stride_out_sf_head_dim==64);
    assert(p.use_packed_ue8m0 && p.attn_sink && p.out_sf_scratchpad && w.y);
    assert(a.page_block_size_fast_div_mod.d==128 && a.extra_page_block_size_fast_div_mod.d==64);
    assert(passes==2);
}
}
"""
    main = r"""
int main() {
    alignas(32) unsigned char storage[20][32];
    void* v[20];
    for(int i=0;i<20;i++) v[i]=storage[i];
    assert(mega_flash_wo_b64(v,20,2,nullptr)==0);
    assert(mega_flash_wo_b64(v,19,2,nullptr)!=0);
    assert(mega_flash_wo_b64(v,20,3,nullptr)!=0);
    v[3]=nullptr;
    assert(mega_flash_wo_b64(v,20,1,nullptr)!=0);
}
"""
    (tmp_path / "abi.cpp").write_text(shim + body + main)
    subprocess.run(
        ["g++", "-std=c++20", "-I.", "-Ireuse/include", "-Ireuse/flash/csrc", "abi.cpp", "-o", "abi"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([str(tmp_path / "abi")], check=True)
