"""Compile the three generated diagnostics with host stubs for print and trap."""

import subprocess

import pytest

from rsi import device, upstream


def test_route_guard(tmp_path):
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("requires verified POD source bundle")
    bank = upstream.read_bundle(upstream.DEFAULT)
    files = device.package(bank)["files"]
    root = "include/deep_gemm_pod/"
    for name in ("common.hpp", "layout/sym_buffer.hpp", "layout/mega_moe.hpp"):
        dst = tmp_path / "deep_gemm_pod" / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_text(files[root + name])
    snippets = {}
    for name in ("comm/mega_moe.hpp", "mega_moe.hpp"):
        generated = files[root + name]
        base = device.pod_header(bank["pod/" + device.DG_ROOT + name], name)
        assert device.pod_reference_comm(generated, name) == base
        with pytest.raises(ValueError):
            device.pod_route_guard(generated, name)
        with pytest.raises(ValueError):
            device.pod_reference_comm(
                generated.replace(">= kConfig.num_max_tokens_per_rank * kConfig.num_topk", "> 384"), name
            )
        order = (
            [
                ("send", "token_topk_idx_ptr[slot_idx]", "const uint32_t weight_bits = *kWorkspace.input"),
                (
                    "inverse",
                    "const uint64_t token_metadata = *kWorkspace.src_token_metadata",
                    "*kWorkspace.token_dst_metadata.get_ptr(src_base,",
                ),
            ]
            if name.startswith("comm/")
            else [
                (
                    "pull",
                    "token_metadata = asc_load_dev(kWorkspace.src_token_metadata",
                    "const uint32_t src_token_idx = source_token",
                )
            ]
        )
        assert generated.count("MEGA_EP8_ROUTE_OOB") == len(order)
        for site, before, after in order:
            mark = generated.index("MEGA_EP8_ROUTE_OOB site=" + site)
            start = generated.rindex("#if defined(MEGA_BACKBONE)", 0, mark)
            end = generated.index("#endif", mark) + len("#endif")
            assert generated.index(before) < start < end < generated.index(after)
            snippets[site] = generated[start:end]
    code = r"""
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <cassert>
#include <string>
namespace layout=deep_gemm_pod::mega_moe::layout;
constexpr layout::Workspace ws{{8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr auto& kConfig=ws.config;
std::string report;
unsigned traps,accesses;
namespace __asc_simt_vf { void printf(const char* fmt) {report+=fmt;} }
namespace __asc_aicore { using __asc_simt_vf::printf; }
void __trap(){ ++traps; }
void trap(){ ++traps; }
"""
    cases = []
    for mode, defines in (
        ("normal", []),
        ("backbone", ["MEGA_BACKBONE"]),
        ("packed", ["MEGA_BACKBONE", "MEGA_POD_PACKED_COMBINE"]),
        ("urma", ["MEGA_BACKBONE", "MEGA_POD_COMBINE_URMA"]),
    ):
        for macro in defines:
            code += f"#define {macro} 1\n"
        for site, snippet in snippets.items():
            fn = f"{mode}_{site}"
            code += f"""template<bool kLowLatency> void {fn}(uint64_t token_metadata) {{
    const uint32_t token_topk_idx=static_cast<uint32_t>(token_metadata);
{snippet}
    ++accesses;
}}
"""
            for ll in ("true", "false"):
                enabled = int(mode == "backbone" and ll == "false")
                cases.append(f'check({fn}<{ll}>,{enabled},"MEGA_EP8_ROUTE_OOB site={site}\\n");')
        for macro in defines:
            code += f"#undef {macro}\n"
    code += (
        """
void check(void (*guard)(uint64_t),bool enabled,const char* label) {
    for (unsigned raw=0; raw<=391; ++raw) {
        report.clear();
        traps=accesses=0;
        guard(0xffffffff00000000ull|raw);
        bool bad=enabled && raw>=384;
        assert(traps==bad && accesses==!bad && report==(bad ? label : ""));
    }
}
int main() {
"""
        + "\n".join(cases)
        + "\n}\n"
    )
    exe = tmp_path / "guard"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", "-x", "c++", "-", "-o", exe],
        input=code,
        text=True,
        check=True,
    )
    subprocess.run([exe], check=True)
