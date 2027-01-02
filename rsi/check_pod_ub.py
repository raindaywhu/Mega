"""Offline B64 AIV1 combine UB check. No launch, timing or claim of device reachability."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from . import device, upstream
else:
    import device
    import upstream


# Generated from the POD lock by device.pod_header. Reject drift before extracting C++.
STAGE_SHA = "c5c5aa7e0b8fdeb54d4d597de55f5244cd6b71be0d4dfa95745293df30147997"
BOUNDED_SHA = "61ea700b034542af6c0ce3047dfd6f00ea08208cec749ec034d41d64addb05cb"
HEADERS = (
    "common.hpp",
    "layout/mega_moe.hpp",
    "layout/sym_buffer.hpp",
    "ascend/tile_ptr.hpp",
    "mega_moe.hpp",
)


def check_binding(root):
    folder = root / "csrc/target40"
    entry = "".join((folder / "ep8_w4a4.hpp").read_text().split())
    chain = "".join((folder / "chain_entry.hpp").read_text().split())
    if (
        "ep8_w4a4<false>(" not in chain
        or (
            "mega_moe_a4_stage<8,384,1,64,6,5120,2304,false,pod64.num_max_progress_blocks,"
            "bfloat16_t,WithRms,false,0,false,6,64,5120>("
        )
        not in entry
    ):
        raise ValueError("unexpected EP8 binding")


def headers(reuse, *, active=False):
    out = {}
    for name in HEADERS:
        src = (reuse / "include/deep_gemm_pod" / name).read_text()
        if name == "mega_moe.hpp":
            digest = upstream.digest(src)
            if digest not in (STAGE_SHA, BOUNDED_SHA):
                raise ValueError("unexpected generated stage")
            if not active and digest == BOUNDED_SHA:
                # Other host probes select original line numbers. Restore just
                # this declaration and verify the entire control before use.
                src = (
                    select(src, (1, 1693))
                    + "    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, "
                    + "rmsnorm_type>(ub_push_token.offset(kNumPushStagesWithEarlyReduce));\n"
                    + "".join(src.splitlines(keepends=True)[1710:])
                )
                if upstream.digest(src) != STAGE_SHA:
                    raise ValueError("unexpected control reconstruction")
        else:
            raw = src.replace("deep_gemm_pod", "deep_gemm").replace("MEGA_POD_", "DEEP_GEMM_")
            if (
                upstream.digest(raw) != upstream.HASHES["pod/" + device.DG_ROOT + name]
                or device.pod_header(raw, name) != src
            ):
                raise ValueError("unexpected POD header")
        out[name] = src
    return out


def select(text, *ranges):
    lines = text.splitlines()
    return "\n".join(line for a, b in ranges for line in lines[a - 1 : b]) + "\n"


def geometry(reuse, limit):
    """Use real result_ptr strides, make_reduce_buffer and non-URMA layout declarations."""
    if type(limit) is not int or not 0 < limit <= 262144:
        raise ValueError("invalid byte limit")
    files = headers(reuse, active=True)
    stage = files["mega_moe.hpp"]
    bounded = upstream.digest(stage) == BOUNDED_SHA
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name in HEADERS[:3]:
            dst = path / "deep_gemm_pod" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(files[name])
        ptr = select(files["ascend/tile_ptr.hpp"], (58, 67), (73, 79))
        decl = select(stage, (105, 106), (121, 121), (123, 123), (130, 130), (174, 187))
        plan = select(stage, (1646, 1647), (1664, 1710 if bounded else 1694))
        exe = path / "layout"
        src = (
            """
#include <cstdio>
#include <deep_gemm_pod/layout/mega_moe.hpp>
using deep_gemm_pod::aligned, deep_gemm_pod::UBSizeBytes, deep_gemm_pod::kNumAIVs;
using deep_gemm_pod::kNumPipeEvents, deep_gemm_pod::kDataBlockBytes;
namespace layout=deep_gemm_pod::mega_moe::layout;
using namespace deep_gemm_pod::mega_moe::layout;
using bfloat16_t=uint16_t;
using float8_e4m3_t=uint8_t;
using vector_bfloat16_t=bfloat16_t[128];
using vector_float=float[64];
"""
            + ptr
            + """
};
template<class T> using ub_ptr=result_ptr<T*,T>;
constexpr Workspace kWorkspace{{8,384,1,64,6,5120,2304,PodUnionSync::kOff,true}};
constexpr auto& kConfig=kWorkspace.config;
constexpr bool kLowLatency=false, kRMSNorm=false, kSentinel=false;
using rmsnorm_type=bfloat16_t;
#define MEGA_POD_COMBINE_URMA 0
#define MEGA_POD_PACKED_COMBINE 0
#define MEGA_BACKBONE 1
"""
            + decl
            + plan
            + """
static_assert(kNumReduceStages==2 && kNumAIVs==64 && ub_reduce_inputs.shape_m==7);
int main() {
    constexpr auto start=ub_reduce_inputs.addr;
    constexpr auto control=make_reduce_buffer<kWorkspace,false,bfloat16_t>(start);
    constexpr auto capped=make_reduce_buffer<kWorkspace,false,bfloat16_t>(start, LIMIT);
    constexpr auto final=make_reduce_buffer<kWorkspace,false,bfloat16_t,true>(0, UBSizeBytes);
    static_assert(final.shape_n==5120 && UBSizeBytes==262144);
    std::printf("%lu %lu %lu %lu %lu\\n", start, control.shape_n, capped.shape_n,
                final.offset(2), ub_reduce_inputs.shape_n);
}
"""
        )
        subprocess.run(
            ["g++", "-std=c++20", "-I", tmp, f"-DLIMIT={limit}", "-x", "c++", "-", "-o", str(exe)],
            input=src,
            text=True,
            capture_output=True,
            check=True,
        )
        return tuple(map(int, subprocess.check_output([exe], text=True).split()))


def chunks(base, width, *, early_calls=None):
    """One B64 token per AIV. Two steps per successful early call, then drain at UB zero."""
    if not 0 < width <= 5120 or width % 128:
        raise ValueError("invalid vector width")
    channel = stage = 0
    while channel < 5120:
        early = early_calls is None or channel < early_calls * 2 * width
        pitch = width if early else 5120
        count = min(5120 - channel, pitch)
        # Non-LL MTE packs six valid routed inputs and one shared input with
        # the actual tail stride. Each stage starts at its full capacity stride.
        begin = (base if early else 0) + stage * 7 * pitch * 2
        yield dict(channel=channel, width=count, start=begin, end=begin + 7 * count * 2)
        channel += count
        stage ^= 1


def report(reuse, limit):
    base, width, capped, final, active = geometry(reuse, limit)

    def scenario(n):
        if not n:
            return None
        spans = list(chunks(base, n))
        peak = max(s["end"] for s in spans)
        return dict(chunks=spans, reserved_end=base + 28 * n, packed_end=peak, margin=limit - peak)

    return dict(
        status="HOST_LAYOUT_ONLY",
        limit=limit,
        final_reserved_end=final,
        active_layout=scenario(active),
        locked=scenario(width),
        capped_model=scenario(capped),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="candidate with generated build/reuse"
    )
    parser.add_argument(
        "--limit", type=int, required=True, help="hypothetical shared address limit in bytes"
    )
    args = parser.parse_args()
    try:
        check_binding(args.root)
        result = report(args.root / "build/reuse", args.limit)
    except (OSError, ValueError, subprocess.SubprocessError):
        parser.exit(2, "Check EP8 binding, pinned generated POD headers, C++20 compiler and byte limit.\n")
    print(json.dumps(result))
    return int(result["active_layout"]["margin"] < 0)


if __name__ == "__main__":
    raise SystemExit(main())
