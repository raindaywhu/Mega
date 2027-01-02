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
    # Both Flash declaration and definition carry the optional v10 operands.
    # Check the precise non-POD surface, not just the number of rewrites.
    assert {
        path
        for path, item in manifest["entries"].items()
        if item["adapted"] and not item["source"].startswith("pod/")
    } == {
        "flash/csrc/ascend_kernels/prefill/sparse/config.h",
        "flash/csrc/ascend_kernels/prefill/sparse/kernel_body.h",
        "include/deep_gemm/bf16_gemm.hpp",
        "include/deep_gemm/experimental/v41f_qkv_lora.hpp",
        "include/deep_gemm/experimental/v41f_wv_o_proj.hpp",
        "include/deep_gemm/fp8_gemm.hpp",
        "include/deep_gemm/mega_gate.hpp",
        "include/deep_gemm/mega_mhc.hpp",
        "include/deep_gemm/mega_moe.hpp",
        "include/deep_gemm/mqa_logits.hpp",
        "include/deep_gemm/paged_sparse_mqa_logits.hpp",
        "include/deepselect/kernel_body.h",
    }
    for path, entry in manifest["entries"].items():
        text = (out / path).read_text()
        assert entry["original"] == upstream.HASHES[entry["source"]]
        assert upstream.digest(text) == entry["output"]
        assert "__global__" not in text and "<<<" not in text
    assert len(list(out.glob("*_probe.asc"))) == 8
    (out / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        device.stage(package, out, False)


HOST_SHIM = r"""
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
    shim = HOST_SHIM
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
    (tmp_path / "abi.cpp").write_text(
        shim + (ROOT / "csrc/target40/flash_bind.hpp").read_text() + body + main
    )
    subprocess.run(
        ["g++", "-std=c++20", "-I.", "-Ireuse/include", "-Ireuse/flash/csrc", "abi.cpp", "-o", "abi"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([str(tmp_path / "abi")], check=True)


def pair_source(package, tmp_path, backbone=False):
    device.stage(package, tmp_path / "reuse", False)
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl_base_rt.h").write_text("using aclrtStream=void*;")
    folder = ROOT / "csrc/target40"
    args = (folder / "index_score.hpp").read_text()
    score = args[args.index("struct ScoreArgs") : args.index("template<bool")]
    common = """
#define __NPU_HOST__
#include <cstdint>
using bfloat16_t=uint16_t;
using float8_e4m3_t=uint8_t;
"""
    code = common + HOST_SHIM + "\nnamespace mega::v41 {\n" + score + "}\n"
    code += '#include "target40/flash_bind.hpp"\n'
    c2 = (folder / "c2.hpp").read_text()
    code += (
        "namespace mega::v41 {\n" + c2[c2.index("struct C2Args") : c2.index("template<unsigned N")] + "}\n"
    )
    shim = (ROOT / "tests/host/kv_abi.cpp").read_text()
    if backbone:
        code += '#define MEGA_BACKBONE 1\n#include "target40/v12_config.hpp"\n'
        shim = (
            shim.replace("calls[20]", "calls[1024]")
            .replace("const QKV& a)", "const QKV& a,uint32_t* slots=nullptr,unsigned epoch=0)")
            .replace(
                "void join_grid() { ++joins; }",
                "void record_edge(unsigned); void join_grid(){++joins;record_edge(0);}",
            )
            .replace("[2]", "[40]")
            .replace(
                "s.table_stride==10 && s.page_bytes==4416 && s.logits.stride_outer==768",
                "s.page_bytes==4352 && s.logits.stride_outer%512==0",
            )
        )
    code += shim
    for entry, inc in (("kv", "index_score"), ("attention", "projections")):
        src = (folder / f"{entry}_entry.hpp").read_text()
        assert src.count("<<<") == 1
        code += (
            src.replace('#include "c2.hpp"', "")
            .replace(f'#include "{inc}.hpp"', "")
            .replace("<<<32,0,stream>>>", "")
        )
    code += (ROOT / ("tests/host/backbone_abi.cpp" if backbone else "tests/host/chain_abi.cpp")).read_text()
    for entry in ("v7", "chain"):
        src = (folder / f"{entry}_entry.hpp").read_text()
        assert src.count("<<<") == 1
        code += (
            src.replace('#include "hc.hpp"', "")
            .replace('#include "ep8_w4a4.hpp"', "")
            .replace("<<<32,0,stream>>>", "")
        )
    if backbone:
        code += (
            (folder / "backbone_entry.hpp")
            .read_text()
            .replace('#include "sparse_stage.hpp"', "")
            .replace('#include "engram_mx.hpp"', "")
            .replace("<<<32,0,stream>>>", "")
        )
        code += (ROOT / "tests/host/backbone_replay.cpp").read_text()
    return code


def test_pair_host_abi(package, tmp_path):
    folder = ROOT / "csrc/target40"
    code = pair_source(package, tmp_path)
    code += r"""
int main() {
    using namespace mega::v41;
    // Give each tensor whose layer offset is computed enough address space.
    // These are untouched BSS objects, with no board memory impersonation.
    alignas(32) static unsigned char storage[58][32];
    alignas(32) static unsigned char backing[17][48*1024*1024];
    void* t[28]; void* z[30]; uint64_t mirror[28];
    for(int i=0;i<28;i++) t[i]=storage[i];
    for(int i=0;i<30;i++) z[i]=storage[28+i];
    int row=0;
    for(int id : {0,1,2,3,4,5,6,7,14,15,20,21,22,23,26}) z[id]=backing[row++];
    t[kv::SWA_IDX]=backing[row++];
    assert(mega_kv_pair(t,28,mirror,10,18560,4416,67840,768,1e-6,nullptr)==0);
    assert(total==5); joins=0;
    total=0;
    assert(mega_attention_pair(t,28,mirror,10,18560,4416,67840,768,z,30,nullptr)==0);
    int expected[]={10,8,9,2,3,4,5,1,6,7,5};
    assert(total==11 && layer==2 && joins==13);
    for(int i=0;i<total;i++) assert(calls[i]==expected[i]);
    for(int l=0;l<2;l++) {
        assert(q[l].q==z[11] && p[l].q==q[l].q && q[l].cache==t[kv::SWA]);
        assert(q[l].cache_page_stride_bytes==67840 && p[l].stride_kv_block==67840);
        assert(p[l].extra_indices==t[kv::MAPPED] && p[l].extra_topk_length==t[kv::USED]);
        assert(p[l].extra_kv==t[kv::LONG_KV] && p[l].extra_num_blocks==640);
        assert(p[l].indices==static_cast<int*>(z[14])+l*8192);
        assert(p[l].attn_sink==static_cast<float*>(z[15])+l*64);
        assert(w[l].y==static_cast<bf16*>(z[26])+l*64*5120);
        assert(q[l].wb==static_cast<uint8_t*>(z[4])+l*36864*1280);
        assert(p[l].stride_q_b==(l ? 32768 : 36864));
    }
    alignas(32) static uint64_t partial[kv::online::Bytes/8];
    assert(mega_attention_v7(t,28,mirror,10,18560,4416,67840,768,z,30,partial,0,nullptr)!=0);
    for(int online=0; online<=1; ++online) {
        total=layer=joins=0;
        assert(mega_attention_v7(t,28,mirror,10,18560,4416,67840,768,z,30,online?partial:nullptr,
                                 online*kv::online::Bytes,nullptr)==0);
        assert(layer==2 && joins==10 && total==8+online);
    }
    for(unsigned i=0;i<ChainCount;i++) initial[i]=0x100000ull+i*0x20000000ull;
    assert(mega_chain_validate(initial,ChainCount,3)==0);
    assert(mega_chain_validate(initial,ChainCount,8)!=0);
    assert(mega_chain_validate(initial,ChainCount-1,3)!=0);
    auto root=initial[39]; initial[39]=initial[4];
    assert(mega_chain_validate(initial,ChainCount,3)!=0);
    initial[39]=root;
    total=layer=joins=0;
    assert(mega_chain_ep8(t,28,mirror,10,18560,4416,67840,768,z,30,partial,kv::online::Bytes,
                           initial,ChainCount,3,nullptr)==0);
    assert(layer==2 && joins==18 && projections==2);
    assert(in3==uintptr_t(q[1].x) && sf3==uintptr_t(q[1].x_sf));
    assert(mega_attention_pair(t,27,mirror,10,18560,4416,67840,768,z,30,nullptr)!=0);
    assert(mega_attention_pair(t,28,mirror,10,18560,4416,67840,512,z,30,nullptr)!=0);
}
"""
    (tmp_path / "pair.cpp").write_text(code)
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-I.",
            "-Ireuse/include",
            "-Ireuse/flash/csrc",
            f"-I{ROOT}/csrc",
            f"-I{folder}",
            "pair.cpp",
            "-o",
            "pair",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([str(tmp_path / "pair")], cwd=tmp_path, check=True)


def test_cross_layer_preflight_stops_on_fault(tmp_path, monkeypatch):
    from rsi import remote

    (tmp_path / "build").mkdir()
    (tmp_path / "tests/target40").mkdir(parents=True)
    (tmp_path / "tests/target40/l2_l3_kv.py").touch()
    monkeypatch.setattr(remote, "device_lock", lambda *_: True)
    monkeypatch.setattr(remote, "inventory", lambda: {})
    monkeypatch.setattr(
        remote, "edge_check", lambda *_: dict(status="EDGE_PASS", detail={"cases": [1, 2, 3]})
    )
    seen = []

    def fake(args, cwd, timeout, **kwargs):
        if "-m" not in args:
            (cwd / "build/target40.so").write_bytes(b"fixture")
            return 0, ""
        assert args[1:5] == ["-m", "rsi.l2_l3", "5", "804"]
        seen.append(args[-1])
        if len(seen) == 2:
            return 1, "device task exception"
        return 0, "DEV_RESULT=" + json.dumps(
            dict(cases=4, negative_control=True, evidence={"stage": args[-1]})
        )

    monkeypatch.setattr(remote, "call", fake)
    with contextlib.ExitStack() as stack:
        r = remote.preflight({"device": 5}, tmp_path, tmp_path, stack)
    assert r["status"] == "NPU_RUNTIME_ERROR"
    assert seen == ["l2_l3_kv", "l2_l3_attn"]
    assert r["cross_layer"]["l2_l3_kv"]["status"] == "EDGE_PASS"
    assert not r["model_verified"] and not r["trace_verified"]


def test_real_deepgemm_partition(package, tmp_path):
    """Run the pinned scheduler's actual C++ iteration with host intrinsics."""
    import ctypes as ct

    import torch

    from mega.target40.kv import score_partition

    device.stage(package, tmp_path / "reuse", False)
    (tmp_path / "deep_gemm").mkdir()
    (tmp_path / "deep_gemm/ascend.hpp").write_text("""
#include <algorithm>
#include <cstdint>
using std::min;
#define __aicore__
#define __host_aicore__
#define __gm__
constexpr uint32_t ceil_div(uint32_t n, uint32_t d) {return (n+d-1)/d;}
""")
    (tmp_path / "walk.cpp").write_text("""
#include <deep_gemm/scheduler/paged_mqa_logits.hpp>
extern "C" int walk(uint32_t *n,uint32_t *meta,int *owners){
    uint32_t ids[64];
    for(unsigned i=0;i<64;i++) ids[i]=i;
    for(int core=0;core<32;core++){
        deep_gemm::PagedMQALogitsScheduler<16,512,64,32> s(core,64,n,ids,meta,nullptr,0,0);
        uint32_t q,offset,splits;
        while(s.next_q_block(q,offset,splits)){
            unsigned row=s.get_q_base(q);
            for(unsigned k=0;k<splits;k++){
                unsigned col=s.get_kv_token_offset(offset,k);
                if(row>=64 || col>=n[row] || col%512 || col>=524288) return 1;
                auto& slot=owners[row*1024+col/512];
                if(slot!=-1) return 2;
                slot=core;
            }
        }
    }
    return 0;
}
""")
    subprocess.run(
        ["g++", "-std=c++20", "-I.", "-Ireuse/include", "-shared", "-fPIC", "walk.cpp", "-o", "walk.so"],
        cwd=tmp_path,
        check=True,
    )
    walk = ct.CDLL(str(tmp_path / "walk.so")).walk
    walk.argtypes = [ct.c_void_p] * 3
    for lengths in [
        [0] * 64,
        [0, 1, 512, 513, 131072, 524288, 0, 127] * 8,
        [524288] + [1] * 63,
        [0] * 63 + [7],
    ]:
        n = torch.tensor(lengths, dtype=torch.int32)
        meta = score_partition(n)
        owners = torch.full((64, 1024), -1, dtype=torch.int32)
        assert walk(n.data_ptr(), meta.data_ptr(), owners.data_ptr()) == 0
        assert torch.equal(owners >= 0, torch.arange(1024) * 512 < n[:, None])
        count = owners[owners >= 0].bincount(minlength=32)
        assert count.max() - count.min() <= 1


@pytest.mark.parametrize(
    "policy",
    [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
        (3, 0, 0),
        (3, 0, 1),
        (3, 1, 1),
        (3, 1, 1, 1, 0, 0),
        (3, 1, 1, 2, 0, 0),
        (3, 1, 1, 2, 64, 0),
        (3, 1, 1, 2, 32, 0),
        (3, 1, 1, 2, 32, 1),
        (3, 1, 1, 2, 32, 2),
        (3, 1, 1, 2, 64, 2),
        (3, 1, 1, 1, 32, 2),
        (3, 1, 1, 1, 64, 1),
        (3, 1, 1, 1, 64, 1, 1, 1, 1),
        (3, 1, 1, 1, 64, 1, 2, 2, 1),
        (3, 1, 1, 1, 64, 1, 0, 0, 2),
        (3, 1, 1, 1, 64, 1, 1, 1, 1, 2, 1, 4),
        (3, 1, 1, 1, 64, 1, 2, 2, 1, 2, 2, 2),
        (3, 1, 1, 1, 64, 1, 1, 1, 0, 1, 0, 0),
    ],
)
def test_backbone_host_abi(package, tmp_path, policy):
    replay_backbone(package, tmp_path, policy)


def replay_backbone(package, tmp_path, policy, *, tpot=False):
    folder = ROOT / "csrc/target40"
    prefix = "#define MEGA_TPOT41_B64\n#define __schedmode__(i)\n" if tpot else ""
    (tmp_path / "backbone.cpp").write_text(prefix + pair_source(package, tmp_path, True))
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            *(["-O2", "-Werror=invalid-offsetof"] if tpot else []),
            "-shared",
            "-fPIC",
            "-I.",
            "-Ireuse/include",
            "-Ireuse/flash/csrc",
            f"-I{ROOT}",
            f"-I{ROOT}/csrc",
            f"-I{folder}",
            f"-DMEGA_V12_WO={policy[9] if len(policy) > 9 else 0}",
            f"-DMEGA_V12_QA={policy[10] if len(policy) > 9 else 0}",
            f"-DMEGA_V12_LEAD={policy[11] if len(policy) > 9 else 0}",
            f"-DMEGA_V11_HC={policy[6] if len(policy) > 6 else 0}",
            f"-DMEGA_V11_QKV={policy[7] if len(policy) > 6 else 0}",
            f"-DMEGA_V11_WV={policy[8] if len(policy) > 6 else 0}",
            f"-DMEGA_V10_Q={policy[3] if len(policy) > 3 else 0}",
            f"-DMEGA_V10_W={policy[4] if len(policy) > 3 else 0}",
            f"-DMEGA_V10_HC={policy[5] if len(policy) > 3 else 0}",
            f"-DMEGA_V9_SYNC={policy[0]}",
            f"-DMEGA_V9_AHEAD={policy[1]}",
            f"-DMEGA_V9_PEAKS={policy[2]}",
            "backbone.cpp",
            str(ROOT / "tests/host/kv_pair.cpp"),
            "-o",
            "backbone.so",
        ],
        cwd=tmp_path,
        check=True,
    )
    from rsi import mpmd

    spec = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec, ahead=bool(policy[1]))
    scopes = mpmd.v9_scopes(stages, policy[0], bool(policy[1]))
    q, w, hc = policy[3:6] if len(policy) > 3 else (0, 0, 0)
    if len(policy) > 3:
        profile = next(k for k, v in mpmd.V10_PROFILES.items() if v == (q, w, hc))
        scopes = mpmd.v10_scopes(stages, profile)
    expected = edge_sequence(scopes, True)
    # Last replay uses route capture. Compare the complete ordered edge
    # sequence, including the 40 diagnostic joins, not only its histogram.
    inner, pipeline = mpmd.V12_PROFILES["pipe"]
    tiles, local = mpmd.V11_PROFILES[inner]
    pipe = (3, 1, 1, *mpmd.V10_PROFILES[tiles], *local, *pipeline)
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""import ctypes
from mega.check_backbone import replay_host
path = {str(tmp_path / "backbone.so")!r}
lib = ctypes.CDLL(path)
from rsi.tpot41 import loaded_revision, REVISION
assert loaded_revision(lib, "{int(tpot)}") == (REVISION if {tpot} else None)
assert lib.mega_v12_policy() == {policy[9] * 100 + policy[10] * 10 + policy[11] if len(policy) > 9 else 0}
assert lib.mega_v11_policy() == {policy[6] * 100 + policy[7] * 10 + policy[8] if len(policy) > 6 else 0}
assert lib.mega_v10_policy() == {q * 1000 + w * 10 + hc}
assert lib.mega_v9_policy() == {policy[0] * 100 + policy[2] * 10 + policy[1]}
replay_host(path)
lib.edge_sequence.restype = ctypes.c_char_p
assert lib.edge_sequence().decode() == {expected!r}
if {policy in ((0, 0, 0), pipe)}:
    from rsi.test.ep8_root_replay import replay_roots
    replay_roots(path, window={policy == pipe})
""",
        ],
        cwd=ROOT,
        check=True,
    )


def edge_sequence(scopes, capture):
    codes = dict(
        grid="G",
        vector="V",
        cube="C",
        team="T",
        retired="R",
        ticket="K",
        tail="E",
        pipe="",
        heads="H",
        scales="S",
        rows="I",
        cols="O",
    )
    return "".join(
        codes[scope] + ("G" if capture and name.endswith(".gate") else "") for name, scope in scopes.items()
    )


def test_preflight_compiles_backbone_first_and_fails_closed(tmp_path, monkeypatch):
    from rsi import remote

    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc/backbone40.asc").touch()
    (tmp_path / "build").mkdir()
    monkeypatch.setattr(remote, "inventory", lambda: {})
    seen = []

    def fake(args, cwd, timeout, limit):
        seen.append(args[-1])
        if "csrc/backbone40.asc" in args:
            return 1, "invalid sparse specialization"
        (cwd / args[-1]).write_bytes(b"diagnostic")
        return 0, ""

    monkeypatch.setattr(remote, "call", fake)
    with contextlib.ExitStack() as stack:
        r = remote.preflight({"device": 2}, tmp_path, tmp_path, stack)
    assert seen == ["build/backbone40.so", "build/target40.so"]
    assert r["status"] == "NPU_BUILD_FAIL" and r["detail"] == "csrc/backbone40.asc"
    assert not r["backbone40"]["launched"] and not r["model_verified"]


def test_ep8_lock_scope_and_faults(tmp_path, monkeypatch):
    from rsi import remote

    locks = []
    monkeypatch.setattr(remote, "device_lock", lambda stack, i: locks.append(i) or i != 6)
    assert remote.reserved_group({"device": 3}, None)
    assert locks == [3]
    locks.clear()
    assert not remote.reserved_group({"device": 3, "reserved_ep8": True}, None)
    assert locks == list(range(7))

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(remote, "call", timeout)
    assert remote.backbone_smoke(tmp_path)["status"] == "NPU_TIMEOUT"


def test_ep8_preflight_requires_complete_rank_receipt(tmp_path, monkeypatch):
    from rsi import remote

    (tmp_path / "csrc").mkdir()
    (tmp_path / "build").mkdir()
    for name in ("backbone40", "pod_ep8", "chain_ep8"):
        (tmp_path / "csrc" / (name + ".asc")).touch()
    locks = []
    monkeypatch.setattr(remote, "device_lock", lambda stack, i: locks.append(i) or True)
    monkeypatch.setattr(remote, "inventory", lambda: {})
    monkeypatch.setattr(remote, "edge_check", lambda *a: pytest.fail("incomplete group must stop"))
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setenv("PYTHONPATH", "")

    def fake(args, cwd, timeout, limit=0):
        if args[0].endswith("bisheng"):
            (cwd / args[-1]).write_bytes(b"fixture")
        else:
            assert locks == list(range(8))
            assert args[2] in ("torch.distributed.run", "rsi.backbone_receipt")
        return 0, ""

    monkeypatch.setattr(remote, "call", fake)
    with contextlib.ExitStack() as stack:
        r = remote.preflight({"device": 2, "reserved_ep8": True}, tmp_path, tmp_path, stack)
    assert r["status"] == "DEV_FAIL" and not r["model_verified"]


def test_backbone_retire_protocol(package, tmp_path):
    device.stage(package, tmp_path / "reuse", False)
    (tmp_path / "c_api").mkdir()
    (tmp_path / "c_api/asc_simd.h").touch()
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-I.",
            "-Ireuse/include",
            f"-I{ROOT}/csrc",
            str(ROOT / "tests/host/retire.cpp"),
            "-o",
            "retire",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./retire"], cwd=tmp_path, check=True)
    for file, calls in (
        ("hc.hpp", ["retire_hc_b64();", "retire_gate_b64();"]),
        ("ep8_w4a4.hpp", ["retire_hc_b64();", "retire_pod_b64<WithRms>();"]),
    ):
        source = (ROOT / "csrc/target40" / file).read_text()
        assert all(source.count(call) == 1 for call in calls)
    for prefix in ("deep_gemm", "deep_gemm_pod"):
        mhc = (tmp_path / "reuse/include" / prefix / "mega_mhc.hpp").read_text()
        for symbol, count in (("L1X", 4), ("L1NewResidual", 1), ("UBNewResidual", 2)):
            assert f"kNum{symbol}Stages = {count};" in mhc
        assert mhc.count("set_intra_blocks<") == 5


def test_v9_sync_protocol(package, tmp_path):
    device.stage(package, tmp_path / "reuse", False)
    root = tmp_path / "reuse/include"
    source = (root / "deep_gemm/mega_gate.hpp").read_text()
    a = source.index("if (k_idx%1024==0)")
    b = source.index("copy_gm_to_l1(l1a", a)
    assert source.index("copy_gm_to_l1(l1b") < a < b
    (tmp_path / "gate_wait.inc").write_text(source[a:b])
    pod = (root / "deep_gemm_pod/mega_moe.hpp").read_text()
    assert (
        "asc_sync_data_barrier(DSB_DDR);\n#endif\n    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);"
        in pod
    )
    assert pod.index("asc_sync_block_wait(PIPE_S, kCleanupReadyID)") < pod.index(
        "asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID)"
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-pthread",
            "-O2",
            "-I.",
            f"-I{ROOT}/csrc",
            str(ROOT / "tests/host/v9_sync.cpp"),
            "-o",
            "sync",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./sync"], cwd=tmp_path, check=True, timeout=45)


@pytest.mark.parametrize("waves,rows", [(1, 32), (2, 32), (2, 64)])
def test_v10_skewed_tiles(package, tmp_path, waves, rows):
    # Compile the actual statements at the load sites. A hidden full barrier
    # would deadlock under the deliberately asymmetric producers in this test.
    device.stage(package, tmp_path / "reuse", False)
    root = tmp_path / "reuse/include"
    q = (root / "deep_gemm/experimental/v41f_qkv_lora.hpp").read_text()
    wo = (root / "deep_gemm/experimental/v41f_wv_o_proj.hpp").read_text()
    hc = (root / "deep_gemm_pod/mega_mhc.hpp").read_text()
    flash = (tmp_path / "reuse/flash/csrc/ascend_kernels/prefill/sparse/kernel_body.h").read_text()

    def snippet(name, src, begin, end, at=0):
        i = src.index(begin, at)
        j = src.index(end, i)
        (tmp_path / (name + ".inc")).write_text(src[i:j].replace("__aicore__", ""))
        return j

    snippet("jobs", flash, "auto get_first_job =", "__ubuf__ UnifiedBufferMemoryPlan* ub_buf_ptr")
    snippet("input", q, "#if MEGA_V10_HC >= 2", "                // Load data and")
    snippet("arrive", q, "#if MEGA_V10_Q", "                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty")
    pos = snippet("lo", flash, "#if MEGA_V10_Q\n", "            asc_copy_gm2l1_nd2nz(")
    snippet("hi", flash, "#if MEGA_V10_Q == 2", "            asc_copy_gm2l1_nd2nz(", pos)
    snippet("wv", wo, "#if MEGA_V10_W", "                copy_gm_to_l1(l1a_wv")
    snippet("hc", hc, "#if MEGA_V10_HC", "            asc_lock(PIPE_MTE2, kUBXBufOffset")
    assert flash.count("if (!mega_slots)\n#endif\n                            asc_sync_inter_arrive") == 2
    assert (
        flash.index("v10::transpose_start")
        < flash.index("asc_ndim_copy_gm2ub(", flash.index("v10::transpose_start"))
        < flash.index("v10::transpose_done")
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-pthread",
            "-O2",
            "-I.",
            f"-I{ROOT}/csrc",
            f"-DMEGA_V10_Q={waves}",
            f"-DMEGA_V10_W={rows}",
            str(ROOT / "tests/host/v10_sync.cpp"),
            "-o",
            "sync",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./sync"], cwd=tmp_path, check=True, timeout=60)


def test_v11_wv_inner_loop(package, tmp_path):
    device.stage(package, tmp_path / "reuse", False)
    wo = (tmp_path / "reuse/include/deep_gemm/experimental/v41f_wv_o_proj.hpp").read_text()
    start = wo.index("        notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);")
    end = wo.index("        // Hand L1 over to O-proj", start)
    (tmp_path / "loop.inc").write_text(wo[start:end])
    assert wo.count('#include "target40/v11_wv.inc"') == 1
    assert "const uint32_t num_total_o_steps = num_m_tiles * kNumOKBlocks;" in wo
    for mode, lead in ((0, 0), (1, 0), (2, 0), (1, 2), (1, 4)):
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-I.",
                f"-I{ROOT}/csrc",
                f"-DMEGA_V12_LEAD={lead}",
                "-DMEGA_V10_W=64",
                f"-DMEGA_V11_WV={mode}",
                str(ROOT / "tests/host/v11_wv.cpp"),
                "-o",
                "wv",
            ],
            cwd=tmp_path,
            check=True,
        )
        subprocess.run(["./wv"], cwd=tmp_path, check=True, timeout=30)


def test_v11_hc_qkv_reuse(package, tmp_path):
    device.stage(package, tmp_path / "reuse", False)
    base = tmp_path / "reuse/include"
    for folder, label in (("deep_gemm", "attn"), ("deep_gemm_pod", "expert")):
        hc = (base / folder / "mega_mhc.hpp").read_text()
        start = hc.index("        const bool mega_joint=")
        end = hc.index("\n", hc.index("        const bool mega_rows=", start))
        first = hc.index("#if MEGA_V11_HC", hc.index("// Admit the final chunk"))
        last = hc.index("        epilogue.drain_flags();", first) + len("        epilogue.drain_flags();")
        (tmp_path / (label + ".inc")).write_text(hc[start:end] + "\n" + hc[first:last])
        assert (
            hc.index("if (!mega_joint)")
            < hc.index("asc_sync_intra_wait(PIPE_MTE3, kIntraPrenormFlagOffset")
            < hc.index("if (!mega_rows)")
            < first
        )
        assert hc.count("asc_sync_inter_arrive(") == 2
    q = (base / "deep_gemm/experimental/v41f_qkv_lora.hpp").read_text()
    assert (
        q.index("mega_column=n_idx/BLOCK_N")
        < q.index("v11::down_done(")
        < q.index("set_intra_block(PIPE_FIX, 0, kQKVReadyEvent)")
    )
    assert (
        q.index("subblock_idx, kQKVReadyEvent);")
        < q.index("v11::down_read(")
        < q.index("copy_gm_to_ub(Layout::kInput")
    )
    assert (
        q.index("0, kQReadyEvent);")
        < q.index("if (mega_slots) asc_sync_inter_wait(PIPE_MTE2, 2)")
        < q.index("copy_gm_to_l1<true>(l1a[k_block_idx]")
    )
    for mode in (1, 2):
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-pthread",
                "-I.",
                f"-I{ROOT}/csrc",
                f"-DMEGA_V11_HC={mode}",
                "-DMEGA_V11_QKV=2",
                str(ROOT / "tests/host/v11_sync.cpp"),
                "-o",
                "sync",
            ],
            cwd=tmp_path,
            check=True,
        )
        subprocess.run(["./sync"], cwd=tmp_path, check=True, timeout=60)


@pytest.mark.parametrize("wo_mode,qa_mode", [(1, 1), (2, 1), (2, 2)])
def test_v12_delayed_tiles(package, tmp_path, wo_mode, qa_mode):
    device.stage(package, tmp_path / "reuse", False)
    base = tmp_path / "reuse/include/deep_gemm/experimental"
    wo = (base / "v41f_wv_o_proj.hpp").read_text()
    qa = (base / "v41f_qkv_lora.hpp").read_text()
    start = wo.index("        const auto sync_mid_stored =")
    end = wo.index("        };", start) + len("        };")
    (tmp_path / "mid.inc").write_text(wo[start:end].replace("__aicore__", ""))
    start = wo.index("#if MEGA_V12_WO == 2", end)
    end = wo.index("                    load_o_a(l1_stage_idx, k_block_idx, 0, BLOCK_K);", start)
    (tmp_path / "expand.inc").write_text(wo[start:end])
    assert wo.index("sync_mid_stored(0);", wo.index("// Prefetch the first half")) < wo.index(
        "load_o_a(1, (core_idx + 1)"
    )
    assert wo.index("sync_mid_stored(1);") < wo.index("load_o_a(1, k_block_idx, 1")
    assert (
        qa.index("store_q_slice(0, BLOCK_K);")
        < qa.index("qa_publish(mega_slots,core_idx,0")
        < qa.index("vf_transform<true, BLOCK_K>")
        < qa.index("store_q_slice(BLOCK_K, kQLoraDim - BLOCK_K);")
        < qa.index("qa_publish(mega_slots,core_idx,1")
    )
    assert qa.count('#include "target40/v12_qa.inc"') == 1
    assert "if (mega_slots && first_n && k_block_idx<2)" in qa
    assert "(mega_slots && kIsQ) ? 16u" in qa
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-pthread",
            "-I.",
            f"-I{ROOT}/csrc",
            f"-DMEGA_V12_WO={wo_mode}",
            f"-DMEGA_V12_QA={qa_mode}",
            str(ROOT / "tests/host/v12_sync.cpp"),
            "-o",
            "sync",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./sync"], cwd=tmp_path, check=True, timeout=60)
