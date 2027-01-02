#include "target40/chain_bind.hpp"
namespace mega::v41 {
using Gate=deep_gemm::mega_gate::layout::KernelArgs<bfloat16_t>;
using HC=deep_gemm::layout::mega_mhc::KernelArgs;
PodHC const* captured=nullptr;
uintptr_t initial[ChainCount];
int gates=0,projections=0,exps=0;
void index_score_online(const ScoreArgs& s) { assert(s.logits.addr!=0); calls[total++]=3; }
void hc_expert_b64(const PodHC& h) {
    auto* v=initial+4+35*gates;
    auto& n=h.norm_args;
    assert(h.gm_layer_input.addr==uintptr_t(w[gates].y));
    assert(h.gm_residual.addr==(gates ? initial[4+29] : initial[0]));
    assert(h.gm_post_mix.addr==(gates ? initial[4+31] : initial[2]));
    assert(n.new_residual.addr==v[19] && h.gm_fn.addr==v[15]);
    assert(h.gm_comb_res_mix.stride_batch==16 && h.mix_args.new_comb_res_mix.stride_batch==16);
    assert(n.y_bf16.addr==v[23] && n.y_sf.addr!=n.y_fp8_sf.addr);
    assert(n.y_fp4.addr==v[0]+pod64.x_A4.offset && n.y_fp8.addr==v[0]+pod64.input.acts.data.offset);
    assert(n.y_sf_stride==80 && n.y_fp8_sf_stride==80 && n.shape_m==64);
}
template<bool Bias> void gate_b64(const Gate& g) {
    auto* v=initial+4+35*gates;
    assert(Bias && g.gm_a.addr==v[23] && g.gm_d.addr==v[14] && g.gm_b.addr==v[12]);
    assert(uintptr_t(g.gate.topk_idx)==v[0]+pod64.input.topk_idx.offset);
    assert(uintptr_t(g.gate.topk_weights)==v[0]+pod64.input.topk_weights.offset);
    assert(g.gate.ep_rank==3 && g.gate.bias==reinterpret_cast<float*>(v[13]));
    gates++;
}
template<bool Rms> void ep8_w4a4(bfloat16_t* out,int32_t* stats,const pod::layout::Weights& wt,
    unsigned valid,float clamp,const pod::layout::SymBuffer& sym,bfloat16_t*,float,bool check_offsets) {
    assert(!check_offsets);
    auto* v=initial+4+35*exps;
    assert(!Rms && valid==64 && sym.rank_idx==3 && sym.base==int64_t(v[0]) && clamp==10.f);
    assert(uintptr_t(out)==v[10] && uintptr_t(stats)==v[11]);
    assert(uintptr_t(wt.l1.data)==v[2] && uintptr_t(wt.shared_l2.sf)==v[9]);
    assert(gates==exps+1);
    exps++;
}
uintptr_t in3, sf3;
template<bool Row> void hc_b64(const HC& h) {
    auto* v=initial+4+35*projections;
    assert(!Row && h.gm_layer_input.addr==v[10] && h.gm_residual.addr==v[19]);
    assert(h.gm_shifted_prev_mix.addr==v[20] && h.norm_args.new_residual.addr==v[29]);
    assert(h.norm_args.y_sf_stride==64 && h.norm_args.y_bf16.addr==v[33]);
    if (projections) {
        assert(h.norm_args.y_fp8.addr==initial[74] && h.norm_args.y_sf.addr==initial[75]);
    } else {
        in3=h.norm_args.y_fp8.addr;
        sf3=h.norm_args.y_sf.addr;
    }
    assert(exps==projections+1);
    projections++;
}
}
