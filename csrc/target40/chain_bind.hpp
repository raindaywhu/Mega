#pragma once
#include "pod_layout.hpp"
#include <deep_gemm/layout/mega_mhc.hpp>

// Compact launch arguments, no pointer chasing in a host-side layer loop.
// Per-layer roots are independent until cross-rank retirement is measured.
namespace mega::v41 {
struct ResidualState { uintptr_t residual, pre, post, comb; };
struct HCBuffers {
    uintptr_t fn, scales, bases, gamma;
    ResidualState next;
    uintptr_t bf16, workspace;
};
struct ExpertLayer {
    pod::layout::SymBuffer sym;
    pod::layout::Weights weights;
    uintptr_t moe, stats, router, bias, gate_tmp;
    HCBuffers expert, projection;
};
struct Chain {
    ResidualState initial;
    ExpertLayer layer[2];
    uintptr_t final_fp8, final_sf;
};
inline constexpr unsigned ChainCount = 4+2*35+2;
inline bool valid_chain(const uintptr_t* v,unsigned count,unsigned rank) {
    if (!v || count!=ChainCount || rank>=8) return false;
    for (unsigned i=0;i<count;++i)
        if (!v[i] || v[i]%32) return false;
    // Never share either root, output state or workspace across the two
    // stages of this diagnostic. Weight sharing is allowed.
    for (unsigned i=0;i<count;++i) {
        if (i>=4 && i<74 && (i-4)%35>=2 && (i-4)%35<10) continue;
        for (unsigned j=0;j<i;++j) if (v[i]==v[j]) return false;
    }
    return true;
}
inline HCBuffers bind_hc(const uintptr_t* v) {
    return {v[0],v[1],v[2],v[3],{v[4],v[5],v[6],v[7]},v[8],v[9]};
}
inline ExpertLayer bind_expert(const uintptr_t* v,unsigned rank) {
    auto linear=[&](unsigned i) {
        return pod::layout::LinearWeights{reinterpret_cast<const uint8_t*>(v[i]),
                                         reinterpret_cast<const int16_t*>(v[i+1])};
    };
    return {{int64_t(v[0]),rank,reinterpret_cast<int64_t*>(v[1])},
            {linear(2),linear(4),linear(6),linear(8)},v[10],v[11],v[12],v[13],v[14],
            bind_hc(v+15),bind_hc(v+25)};
}
inline Chain bind_chain(const uintptr_t* v,unsigned rank) {
    return {{v[0],v[1],v[2],v[3]},{bind_expert(v+4,rank),bind_expert(v+39,rank)},v[74],v[75]};
}

template<class Args,class Norm>
__aicore__ inline Args shifted_args(const HCBuffers& dst,ResidualState src,uintptr_t x,Norm norm) {
    norm.weight={5120,dst.gamma};
    norm.new_residual={20480,dst.next.residual};
    norm.eps=1.e-6f;
    norm.scale=1.f;
    return {{20480,src.residual},{20480,dst.fn},reinterpret_cast<__gm__ float*>(dst.workspace),
            norm,{5120,x},{4,src.pre},{4,src.post},{4,src.comb,16},
            {{3,dst.scales},{24,dst.bases},{4,dst.next.pre},{4,dst.next.post},{4,dst.next.comb,16},
             1.e-6f,1.e-6f,2.f,1.e-6f,20}};
}
template<class BF16>
__aicore__ inline PodHC expert_args(const ExpertLayer& e,ResidualState state,uintptr_t wo,
    deep_gemm::mega_gate::layout::KernelArgs<BF16>& g) {
    deep_gemm_pod::layout::mega_mhc::NormArgs n{
        64,{0},{0},0,0,{0},{0},{0},{0},0,{0},0};
    g.gm_b={5120,e.router,5120};
    g.gm_d={384,e.gate_tmp,384};
    g.gate.bias=reinterpret_cast<__gm__ float*>(e.bias);
    g.gate.routed_scaling_factor=1.5f;
    bind_pod_b64(n,g,e.sym,e.expert.bf16);
    return shifted_args<PodHC>(e.expert,state,wo,n);
}
__aicore__ inline deep_gemm::layout::mega_mhc::KernelArgs projection_args(
    const ExpertLayer& e,uintptr_t fp8,uintptr_t sf) {
    // BF16 always available as a tap. The next QKV takes column-major SF.
    deep_gemm::layout::mega_mhc::NormArgs n{
        64,{0},{0},0,0,{5120,e.projection.bf16},{5120,fp8},{80,sf},64};
    return shifted_args<deep_gemm::layout::mega_mhc::KernelArgs>(
        e.projection,e.expert.next,e.moe,n);
}
} // namespace mega::v41
