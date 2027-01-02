"""Run the diagnostic's comparison body on CPU. No SIMT or timing simulation."""

import subprocess

from rsi import device


def test_comparison_body(tmp_path):
    src = (
        r"""
#include <cstdint>
#include <cstdio>
namespace __asc_simt_vf { using std::printf; }
struct { uint32_t num_ranks = 8; } kConfig;
void probe(unsigned rank_idx, unsigned core_idx, unsigned thread_idx,
           const int64_t* ub_offsets, const volatile int64_t* mega_gm_offsets) {
"""
        + device.OFFSET_PROBE
        + r"""
}
int main() {
    for (unsigned rank=0; rank<8; ++rank)
        for (unsigned core=0; core<12; ++core) {
            int64_t gm[8], ub[8];
            for (int i=0; i<8; ++i)
                gm[i]=ub[i]=(int64_t(i)-rank)*(1LL<<34);
            probe(rank, core, 0, ub, nullptr);
            probe(rank, core, 1, ub, gm);
            probe(rank, core, 0, ub, gm);
            for (int i=0; i<8; ++i) {
                ub[i] ^= (1LL<<40);
                probe(rank, core, 0, ub, gm);
            }
        }
}
"""
    )
    exe = tmp_path / "compare"
    subprocess.run(
        ["g++", "-O2", "-std=c++20", "-x", "c++", "-", "-o", exe], input=src, text=True, check=True
    )
    assert subprocess.check_output([exe], text=True).splitlines() == [
        f"MEGA_L0_OFFSETS rank={rank} core={core} compared=8 different={n}"
        for rank in range(8)
        for core in range(12)
        for n in range(9)
    ]
