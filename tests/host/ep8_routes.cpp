// Only synthetic words and typed host allocations. No peer access or cache model.
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <vector>

using deep_gemm_pod::FRAC_MN;
namespace layout = deep_gemm_pod::mega_moe::layout;
namespace simt { using layout::ceil_div; }
constexpr layout::Workspace kWorkspace{{8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr auto& kConfig=kWorkspace.config;
constexpr uint32_t slots=kConfig.num_max_tokens_per_rank*kConfig.num_topk;
static_assert(slots==384 && kConfig.num_src_slots_per_expert==384);
constexpr bool kLowLatency=false, kSlots=false, kPackedCombine=false;
constexpr uint64_t meta_bank=0;
#define __simt_callee__
#include "stride.inc"
#undef __simt_callee__

// Address calculations stop at integer offsets, including all negative tests.
constexpr uint64_t base=0x100000000ull;
uint32_t* inverse(uint64_t src_base, uint64_t token_metadata) {
#include "inverse.inc"
}

uint32_t combine(uint64_t metadata) {
#include "combine.inc"
    return combine_m_idx;
}

struct Targets { uint64_t inverse_byte, act_byte, scale_byte; uint32_t rank, row; };
Targets targets(uint64_t token_metadata, uint32_t src_rank_idx) {
    const uint64_t remote_base=base;
#include "pull.inc"
    const auto offsets=[](auto* act, auto* scale, int) {
        return std::array<uint64_t,2>{uintptr_t(act)-base,uintptr_t(scale)-base};
    }(
#include "acts.inc"
        0);
    const uint32_t metadata=combine(token_metadata) | (src_rank_idx<<24);
#include "unpack.inc"
    return {uintptr_t(inverse(base,token_metadata))-base,offsets[0],offsets[1],dst_rank_idx,combine_m_idx};
}

void check_edges() {
    std::array<bool,slots> seen{};
    for (unsigned route=0;route<slots;++route) {
        auto t=targets((0x3f800000ull<<32)|route,7);
        assert(t.inverse_byte==kWorkspace.token_dst_metadata.offset+4*route);
        assert(t.act_byte==kWorkspace.x_A4.offset+(route/6)*2560);
        assert(t.scale_byte==kWorkspace.x_A4_sf.offset+(route/6)*160);
        assert(t.rank==7 && t.row==(route%6)*64+route/6 && !seen[t.row]);
        seen[t.row]=true;
    }
    // One past the table still maps into live data. The combine row can look valid.
    const auto bad=targets(slots,0);
    assert(bad.inverse_byte==kWorkspace.x_A4.offset);
    assert(bad.act_byte==kWorkspace.x_A4_sf.offset);
    assert(bad.scale_byte==kWorkspace.x_A4_sf.offset+64*160);
    assert(bad.scale_byte+160<=kWorkspace.num_aligned_bytes);
    assert(bad.row==64 && bad.rank==0 && bad.row==targets(1,0).row);
    assert(targets(389,0).row==384);
    assert(targets(0xffffffffu,0).rank>=8);
    assert(kWorkspace.input.topk_weights.offset+4*slots==kWorkspace.routed.l1_acts.data.offset);
}

void replay() {
    std::vector<uint64_t> records(kConfig.num_src_indices);
    std::vector<bool> used(records.size());
    for (unsigned s=0;s<8;++s) for (unsigned e=0;e<48;++e) for (unsigned n=0;n<slots;++n) {
        const auto i=kConfig.get_src_metadata_idx(e,s,n);
        assert(i<records.size() && !used[i]);
        used[i]=true;
    }
    assert(records.size()==8*48*slots);
    std::array<uint32_t,slots> weights{};
    std::iota(weights.begin(),weights.end(),0x3e000000u);
    const auto remote_base=uintptr_t(records.data())-kWorkspace.src_token_metadata.offset;
    const uint64_t weights_base=uintptr_t(weights.data())-kWorkspace.input.topk_weights.offset;
    // One expert, up to 64 distinct tokens per source. Include empty source runs,
    // a disproportionately hot peer, and uneven M-fracs on both sides of 256.
    for (unsigned num_expert_tokens=1;num_expert_tokens<=512;++num_expert_tokens) {
        const unsigned local_expert_idx=num_expert_tokens%48;
        std::fill(records.begin(),records.end(),~uint64_t{0});
        std::array<uint32_t,8> counts{},ub_src_m_end{};
        for (unsigned i=0;i<num_expert_tokens;++i) {
            const unsigned rank_idx=(3*(i/64)+5)%8, slot_idx=counts[rank_idx]++;
            const unsigned id=slot_idx*6+(rank_idx+local_expert_idx)%6;
            std::array<uint32_t,64> routes{};
            routes[slot_idx]=id;
            const auto* token_topk_idx_ptr=routes.data();
            const uint64_t buffer=weights_base;
            auto asc_stcg=[&](uint64_t* dst,uint64_t word) {
                assert(*dst==~uint64_t{0} && word==((uint64_t(weights[id])<<32)|id));
                *dst=word;
            };
#include "send.inc"
        }
        std::partial_sum(counts.begin(),counts.end(),ub_src_m_end.begin());
        const auto src_m_stride=get_src_m_stride(num_expert_tokens,(num_expert_tokens+63)/64);
        const uint64_t buffer=remote_base;
        std::array<bool,512> visited{};
        for (unsigned m_idx=0;m_idx<num_expert_tokens;++m_idx) {
#include "lookup.inc"
            assert(src_rank_idx<8 && src_slot_idx<counts[src_rank_idx]);
            assert(!visited[src_m_idx]);
            visited[src_m_idx]=true;
            const auto id=src_slot_idx*6+(src_rank_idx+local_expert_idx)%6;
            assert(token_metadata==((uint64_t(weights[id])<<32)|id));
            const auto rows=layout::get_expert_block_rows(num_expert_tokens,num_expert_m_blocks,expert_m_block_idx);
            assert(rows.begin<=m_idx && m_idx<rows.end);
        }
    }
}

int main() { check_edges(); replay(); }
