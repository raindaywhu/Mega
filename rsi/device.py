"""Build a versioned device include tree from upstream.py's verified source bank.

No git commands, upstream scripts, or symlinks are needed on the server.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import tempfile
from pathlib import Path

if __package__:
    from . import upstream
else:
    import upstream

PINS = upstream.PINS
ROOT = "build/reuse"
DG_ROOT = "deep_gemm/include/deep_gemm/"
FLASH_ROOT = "csrc/ascend_kernels/prefill/sparse/"
KV_ROOT = "csrc/attention/kv_compress_epilog_v2/op_kernel/"
SPECS = {
    "experimental/v41f_qkv_lora.hpp": ("v41f_qkv_lora_kernel", "QKVLoRAArgs"),
    "experimental/v41f_wv_o_proj.hpp": ("v41f_wv_o_proj_kernel", "WvOProjArgs"),
    "mega_mhc.hpp": ("mega_mhc_kernel", "KernelArgs"),
    "mega_gate.hpp": ("mega_gate_impl", "layout::KernelArgs<bfloat16_t>"),
    "mega_moe.hpp": ("mega_moe_impl", None),
}


def once(text, needle, replacement):
    if text.count(needle) != 1:
        raise ValueError("unexpected source for " + needle)
    return text.replace(needle, replacement)


def dg_stage(src, name, arg):
    # Keep upstream internal returns inside the new device function. Never
    # substitute these statements directly into the layer loop.
    prefix = "__global__ __mix__(1, 2) void " + name + "("
    stage = "__aicore__ inline void " + name + "_stage("
    if arg:
        src = once(src, prefix + arg + ")", stage + "const " + arg + "& layer_args)")
        src = once(src, "get_replicated_args<" + arg + ">()", "layer_args")
    else:
        src = once(src, prefix, stage)
    src = once(src, "    asc_init();", "    // Caller owns one-time initialization.")
    if name == "v41f_wv_o_proj_kernel":
        # Separate both the host argument type and device constants/helpers.
        src = src.replace("deep_gemm::experimental", "deep_gemm::mega_wo")
    if any(key in src for key in ("__global__", "get_replicated_args<", "asc_init();", "<<<")):
        raise ValueError("residual launcher in " + name)
    return "// Local stage experiment. Modified from DeepGEMM-Ascend " + PINS["deepgemm"] + ".\n" + src


EXTRA = {
    "mqa_logits.hpp": ("mqa_logits_impl", "paged_mqa_logits_impl"),
    "paged_sparse_mqa_logits.hpp": ("paged_sparse_mqa_logits_impl",),
    "fp8_gemm.hpp": ("fp8_gemm_impl",),
}


def explicit_stages(src, names):
    # These entry points already take normal arguments. Keep only the 1C2V
    # class of GEMM here. Pure-Cube dispatch needs a different participant plan.
    if src.count("    asc_init();") != len(names):
        raise ValueError("unrecognized initialization")
    for name in names:
        mix = "1, kDirectStore ? 0 : 2" if name == "fp8_gemm_impl" else "1, 2"
        src = once(
            src,
            "__global__ __mix__(" + mix + ") void " + name + "(",
            "__aicore__ inline void " + name + "_stage(",
        )
    replacement = (
        '    static_assert(!kDirectStore, "This stage requires the mixed GEMM variant");'
        if names == ("fp8_gemm_impl",)
        else "    // Caller owns one-time initialization."
    )
    src = src.replace("    asc_init();", replacement)
    if any(key in src for key in ("__global__", "get_replicated_args<", "asc_init();", "<<<")):
        raise ValueError("residual launcher")
    return "// Local stage experiment. Modified from DeepGEMM-Ascend " + PINS["deepgemm"] + ".\n" + src


def flash_stage(src):
    # The body already is a device function. Remove its adjacent host launch
    # and standalone entry. Keep param, aux and per-stage flag semantics intact.
    marker = "template<typename Kernel>\n__global__ __mix__(1, 2) void sparse_attn_fwd_kernel("
    if src.count(marker) != 1 or "void Kernel<CONFIG>::sparse_attn_fwd_kernel_devfunc(" not in src:
        raise ValueError("unrecognized FlashMLA implementation")
    body = src.split(marker)[0]
    body = once(
        body, "    AscendC::InitSocState();", "    // Caller must cover InitSocState at outer entry."
    )
    if "__global__" in body or "<<<" in body:
        raise ValueError("unexpected FlashMLA launch")
    return (
        "// Local stage experiment from FlashMLA " + PINS["flashmla"] + ".\n" + body + "\n} // namespace\n"
    )


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def generate(bank):
    """Select the transitive device headers only, never raw Python or tests."""
    upstream.verify(bank)
    out = {}
    manifest = {"pins": PINS, "checks": "source transformation only", "entries": {}}

    def add(dest, key, edit=None):
        path = Path(dest)
        if path.is_absolute() or ".." in path.parts or dest in out:
            raise ValueError(f"bad device path {dest}")
        original = bank[key]
        text = original if edit is None else edit(original)
        if "__global__" in text or "<<<" in text:
            raise ValueError(f"standalone launch in {dest}")
        out[dest] = text
        manifest["entries"][dest] = dict(
            source=key,
            original=upstream.digest(original),
            output=upstream.digest(text),
            adapted=original != text,
        )
        return text

    todo = set(SPECS) | set(EXTRA)
    seen = set()
    while todo:
        name = min(todo)
        todo.remove(name)
        seen.add(name)

        def convert(text, name=name):
            if name in SPECS:
                return dg_stage(text, *SPECS[name])
            if name in EXTRA:
                return explicit_stages(text, EXTRA[name])
            return text

        text = add("include/deep_gemm/" + name, "deepgemm/" + DG_ROOT + name, convert)
        todo.update(set(re.findall(r'^\s*#include [<"]deep_gemm/([^>"]+)[>"]', text, re.M)) - seen)

    for suffix in ("common", "quant_fp4_g16", "quant_fp8"):
        name = "kv_compress_epilog_v2_" + suffix + ".h"
        add("vllm_vf/" + name, "vllm/" + KV_ROOT + name)
    flash = [FLASH_ROOT + k + ".h" for k in ("kernel", "kernel_body", "config", "fast_div_mod")]
    flash += ["csrc/params.h", "csrc/cuda_kernels/kv_cache_format.h"]
    flash += [
        "csrc/3rdparty/kerutils/include/kerutils/" + k
        for k in ("kerutils_for_ascend_npu.h", "common/common.h", "device/ascend/common.h")
    ]
    for path in flash:
        add("flash/" + path, "flashmla/" + path, flash_stage if path.endswith("/kernel_body.h") else None)
    for name in sorted(PINS):
        add(f"licenses/{name}/LICENSE", f"{name}/LICENSE")
    out["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True)
    return out


def package(bank):
    files = {**generate(bank), **PROBES, "layout_probe.cpp": HOST}
    return dict(files=files, sha=fingerprint(files))


def workspace(pkg):
    return {f"{ROOT}/{rel}": text for rel, text in pkg["files"].items()}


HOST = r"""
#include <algorithm>
#include <cstdio>
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
#include <deep_gemm/layout/mega_mhc.hpp>
#include <deep_gemm/layout/mega_gate.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
using namespace deep_gemm;
int main() {
    using namespace layout::mega_mhc;
    constexpr MegaHCWorkspaceLayout<kNumHCOutputs,kNumKSplits> hc(64);
    static_assert(hc.num_bytes == 53248);
    static_assert(kNumAICores == 32 && kNumAIVs == 64);
    static_assert(sizeof(experimental::QKVLoRAArgs)==160 && sizeof(mega_wo::WvOProjArgs)==80);
    std::printf("MHC_workspace_bytes=%llu MHC_arg_bytes=%zu\n",
                (unsigned long long)hc.num_bytes, sizeof(KernelArgs));
    for(unsigned cap: {64,128,512,2048,4096}) {
        mega_moe::layout::Workspace w{{8,384,1,cap,6,5120,2304}};
        std::printf("cap=%u bytes=%llu MiB=%llu ring_rows=%llu\n",cap,
            (unsigned long long)w.num_aligned_bytes,
            (unsigned long long)(w.num_aligned_bytes>>20),
            (unsigned long long)w.config.num_ring_rows);
    }
}
"""

# Type/instantiation test only. No host wrapper, no allocations or launches.
QKV = r"""
#include "target40/projections.hpp"
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
using namespace deep_gemm;
#ifndef DG_DEVICE_CODE
#error "Bisheng device build required"
#endif
__global__ __mix__(1, 2) void mega_qkv_compile_probe(experimental::QKVLoRAArgs args) {
    asc_init();
    mega::v41::qkv_b64(args);
}
__global__ __mix__(1, 2) void mega_wo_compile_probe(mega_wo::WvOProjArgs args) {
    asc_init();
    mega_wo::v41f_wv_o_proj_kernel_stage<64, true>(args);
}
"""

FLASH = r"""
#include "ascend_kernels/prefill/sparse/kernel_body.h"
using namespace ascend::prefill::sparse_fwd;
using F = Kernel<Config{SparseAttnFwdMode::Decode,64,640,true,ModelType::V41,ModelType::V41_FP4,true,false}>;
__global__ __mix__(1,2) void mega_flash_compile_probe(F::Params p, F::AuxParams aux) {
    AscendC::InitSocState();
    F::sparse_attn_fwd_kernel_devfunc(p,aux);
}
"""


PROBES = {
    "qkv_wo_probe.asc": QKV,
    "flash_probe.asc": FLASH,
    "score_probe.asc": r"""
#include "target40/index_score.hpp"
#include <deep_gemm/paged_sparse_mqa_logits.hpp>
#include <deep_gemm/fp8_gemm.hpp>
__global__ __mix__(1,2) void mega_score_probe(mega::v41::ScoreArgs a) {
    asc_init();
    mega::v41::index_score<false, 64, false>(a);
}
""",
    "kv_probe.asc": r"""
#include "kv_compress_epilog_v2_quant_fp4_g16.h"
#include "kv_compress_epilog_v2_quant_fp8.h"
""",
    "hc_gate_probe.asc": r"""
#include "target40/hc.hpp"
__global__ __mix__(1,2) void mega_hc_probe(mega::v41::HC a) {
    asc_init();
    mega::v41::hc_b64<false>(a);
}
__global__ __mix__(1,2) void mega_gate_probe(mega::v41::Gate a) {
    asc_init();
    mega::v41::gate_b64<true>(a);
}
""",
    "ep8_control_probe.asc": r"""
#include "target40/ep8_w4a8.hpp"
using namespace mega::v41;
__global__ __mix__(1,2) void mega_ep_probe(__gm__ bfloat16_t* out, __gm__ int32_t* stats,
                                           moe::layout::Weights w, moe::layout::SymBuffer s) {
    asc_init();
    ep8_w4a8<64, false>(out, stats, w, 64, 10.0f, s, nullptr, 0.0f);
}
""",
}


def stage(pkg, output, host_check):
    # Reuse only a byte-identical set. Never mix headers from two revisions.
    expected = pkg["files"]
    if output.exists():
        paths = list(output.rglob("*"))
        if (
            output.is_symlink()
            or any(p.is_symlink() for p in paths)
            or {p.relative_to(output).as_posix(): p.read_bytes() for p in paths if p.is_file()}
            != {k: v.encode() for k, v in expected.items()}
        ):
            raise ValueError(f"unexpected/stale files in {output}, choose a fresh directory")
    else:
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            tree = Path(tmp) / "data"
            for rel, value in expected.items():
                dest = tree / rel
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(value.encode())
            tree.rename(output)
    if host_check:
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "layout_probe"
            sp.run(
                [
                    "g++",
                    "-std=c++20",
                    "-I",
                    str(output / "include"),
                    str(output / "layout_probe.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            sp.run([str(exe)], check=True)


# Lexical evidence only. A reviewer must still establish reachability from the
# production loop, outputs used by successors, and numerical equivalence.
CALLS = {
    "kv": ("VFProcessMxFp4Group16RowBatchPerfVF", "VFProcessMxFp8FullRowPerfVF"),
    "score": ("paged_mqa_logits_impl_stage", "mqa_logits_core_impl", "mqa_logits_impl_stage"),
    "qkv": ("v41f_qkv_lora_kernel_stage", "qkv_projection"),
    "flash": ("sparse_attn_fwd_kernel_devfunc",),
    "wo": ("v41f_wv_o_proj_kernel_stage",),
    "hc": ("mega_mhc_kernel_stage",),
    "gate": ("mega_gate_impl_stage",),
    "sparse_score": ("paged_sparse_mqa_logits_impl_stage", "paged_sparse_mqa_prefetch_kv"),
    "ep": ("mega_moe_impl_stage",),
}
PORTS = "mega/target40/ports.json"


def audit_calls(files, gate):
    from posixpath import dirname, normpath

    overrides = json.loads(files.get(PORTS, "{}"))
    if not isinstance(overrides, dict) or not set(overrides) <= set(CALLS):
        raise ValueError(f"{PORTS}: key must be an operator ID")
    # Traverse only Mega headers included by target40.asc, never the generated
    # definitions themselves, tests or plain declarations in other files.
    todo = ["csrc/target40.asc"]
    code = {}
    while todo:
        path = todo.pop()
        if path in code:
            continue
        text = files.get(path, "")
        clean = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
        for inc in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)[">]', clean, re.M):
            for folder in (dirname(path), "csrc"):
                rel = normpath(folder + "/" + inc)
                if rel.startswith("csrc/") and rel in files:
                    todo.append(rel)
                    break
        code[path] = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
    receipt = {}
    for key in gate.get("reuse", []):
        if key not in CALLS:
            raise ValueError(f"unknown operator ID {key}")
        sites = []
        for path, text in sorted(code.items()):
            for symbol in CALLS[key]:
                match = re.search(r"\b" + symbol + r"\s*(?:<[^;{}]*?>\s*)?\(", text)
                if match:
                    sites.append(
                        dict(path=path, symbol=symbol, line=text.count("\n", 0, match.start()) + 1)
                    )
        port = overrides.get(key)
        if port is not None:
            required = ("reason", "source", "file", "symbol", "differential")
            if (
                not isinstance(port, dict)
                or not all(isinstance(port.get(k), str) and port[k].strip() for k in required)
                or port["file"] not in code
                or not port["symbol"].isidentifier()
                or not re.search(r"\b" + port["symbol"] + r"\b", code[port["file"]])
            ):
                raise ValueError(f"{PORTS}: incomplete port evidence for {key}")
        if not sites and not port:
            raise ValueError(
                f"{key}: call {CALLS[key]} from target40 or document a verified port in {PORTS}"
            )
        receipt[key] = dict(sites=sites, port=port)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=upstream.DEFAULT)
    parser.add_argument("--out", type=Path, default=upstream.HERE.parent / ROOT)
    parser.add_argument("--host-check", action="store_true")
    parser.add_argument("--build", action="store_true", help="compile the target40 library with Bisheng")
    args = parser.parse_args()
    pkg = package(upstream.read_bundle(args.upstream))
    stage(pkg, args.out, args.host_check)
    if args.build:
        if __package__:
            from . import remote
        else:
            import remote
        root = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
        if not root or args.out.resolve() != upstream.HERE.parent / ROOT:
            parser.error("--build needs CANN and the default output path")
        args_cce = remote.build_args(Path(root), "csrc/target40.asc", "build/target40.tmp.so", reuse=True)
        sp.run(args_cce, cwd=upstream.HERE.parent, check=True)
        os.replace(
            upstream.HERE.parent / "build/target40.tmp.so", upstream.HERE.parent / "build/target40.so"
        )
    print("Device tree", args.out, pkg["sha"], "No device execution.")


if __name__ == "__main__":
    main()
