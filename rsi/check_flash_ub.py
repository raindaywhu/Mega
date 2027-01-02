"""Measure the locked H64 Flash decode UB structs on CPU. No CANN or device launch."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from . import device, upstream
else:
    import device
    import upstream


def check_binding(root):
    binding = (root / "csrc/target40/flash_wo.hpp").read_text(encoding="utf-8")
    alias = "using Flash = sparse::Kernel<sparse::Config{SparseAttnFwdMode::Decode, 64, 640, true, ModelType::V41, ModelType::V41_FP4, true, false}>;"
    if re.findall(r"usingFlash=[^;]+;", "".join(binding.split())) != ["".join(alias.split())]:
        raise ValueError("unexpected Flash specialization")


def locked(reuse, name):
    """Only accept the pinned layouts and the exact generated signature edit."""
    text = (reuse / "flash" / name).read_text(encoding="utf-8")
    if name == device.FLASH_ROOT + "config.h":
        original = text.replace(device.TILE_ARGS, "")
        if device.flash_config(original) != text:
            raise ValueError("unexpected Flash adaptation")
        text = original
    if upstream.digest(text) != upstream.HASHES["flashmla/" + name]:
        raise ValueError("unrecognized Flash header")
    return text


def declarations(reuse):
    kernel = locked(reuse, device.FLASH_ROOT + "kernel.h")
    fmt = locked(reuse, "csrc/cuda_kernels/kv_cache_format.h")
    cfg = locked(reuse, device.FLASH_ROOT + "config.h")
    return (
        kernel[kernel.index("struct Config {") : kernel.index("template<SparseAttnFwdMode")]
        + fmt[fmt.index("template<ModelType MT>") : fmt.index("// A CTA")]
        + cfg[cfg.index("static constexpr uint32_t NUM_UINT8_IN_VEC") : cfg.index("struct CrossCoreFlags")]
        + "};\n}\n"
    )


# Only the types and constant helpers needed for the layout declarations.
HOST = """
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#define __aicore__
using bf16 = uint16_t;
using float8_e4m3_t = uint8_t;
enum class ModelType { V41, V41_FP4 };
enum class SparseAttnFwdMode { Decode, Prefill };
template<SparseAttnFwdMode M> constexpr bool is_decode_v = M == SparseAttnFwdMode::Decode;
template<SparseAttnFwdMode, bool> using ParamT = void;
constexpr bool is_valid_kv_format_pair(ModelType a, ModelType b) {
    return a == ModelType::V41 && b == ModelType::V41_FP4;
}
namespace ku {
constexpr unsigned ceil_div(unsigned x, unsigned y) { return (x+y-1)/y; }
constexpr unsigned ceil(unsigned x, unsigned y) { return ceil_div(x,y)*y; }
}
"""

PROBE = """
using namespace ascend::prefill::sparse_fwd;
template<unsigned Index> void probe() {
    using F = Kernel<Config{SparseAttnFwdMode::Decode, 64, Index, true,
                            ModelType::V41, ModelType::V41_FP4, true, false}>;
    using P = typename F::UnifiedBufferMemoryPlan;
    static_assert(Index % 128 == 0 && F::NUM_INDEX_BUFS == 4 && F::MMA_M_PER_V == 32);
    static_assert(F::FP8_UB_TOKEN_BYTES == 544 && F::FP4_UB_TOKEN_BYTES == 288);
    std::printf("%u %u %zu %zu %zu %zu %zu %zu %zu\\n", F::NUM_UB_KV_BUFS, Index,
        offsetof(P,gathered_kv_fp4), offsetof(P,vf_scratchpad), offsetof(P,o_block_max),
        offsetof(P,q_frag), offsetof(P,row_max_max_delta), sizeof(P),
        sizeof(typename F::UnifiedBufferMemoryPlanForSFTranspose));
}
int main() { probe<640>(); probe<256>(); }
"""
FIELDS = "kv_slots index_block fp4 scratch o_max q_frag delta plan transpose".split()


def layouts(reuse):
    body = declarations(reuse)
    marker = "NUM_UB_KV_BUFS = !IS_DECODE ? 2 : 3;"
    # Sensitivity only. No change to the generated tree or device sources.
    two = device.once(body, marker, "NUM_UB_KV_BUFS = 2;")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "layout"
        for variant in (body, two):
            subprocess.run(
                ["g++", "-std=c++20", "-x", "c++", "-", "-o", str(exe)],
                input=HOST + variant + PROBE,
                text=True,
                check=True,
                capture_output=True,
            )
            output = subprocess.check_output([str(exe)], text=True)
            for line in output.splitlines():
                rows.append(dict(zip(FIELDS, map(int, line.split()), strict=True)))
    if [(r["kv_slots"], r["index_block"]) for r in rows] != [(3, 640), (3, 256), (2, 640), (2, 256)]:
        raise ValueError("invalid layout matrix")
    return rows


def compare(rows, limit):
    if not 0 < limit <= 256 * 1024:
        raise ValueError("invalid limit")
    # SF transpose starts at UB address zero, with a placeholder for the O accumulator.
    return [dict(r, margin=limit - max(r["plan"], r["transpose"])) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="checkout containing build/reuse")
    parser.add_argument("--limit", type=int, required=True, help="hypothetical common UB ceiling in bytes")
    args = parser.parse_args()
    try:
        check_binding(args.root)
        rows = compare(layouts(args.root / "build/reuse"), args.limit)
    except (OSError, ValueError, subprocess.SubprocessError):
        parser.exit(2, "Verify H64 binding, locked generated headers, g++ C++20 support and limit.\n")
    print(json.dumps(dict(status="HOST_LAYOUT_ONLY", limit=args.limit, locked=rows[0], models=rows[1:])))
    return int(rows[0]["margin"] < 0)


if __name__ == "__main__":
    raise SystemExit(main())
