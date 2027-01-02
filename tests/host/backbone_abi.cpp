// Device math is checked separately. Replay the actual argument packer and
// device loop with stage spies, including HC/Gate/POD parameter binding.
#include "target40/chain_bind.hpp"
constexpr int PIPE_ALL=0;
void asc_sync_pipe(int) {}
namespace mega::v41 {
using Gate=deep_gemm::mega_gate::layout::KernelArgs<bfloat16_t>;
using HC=deep_gemm::layout::mega_mhc::KernelArgs;
unsigned scope[11];
char sequence[400];
unsigned edges;
extern "C" const char* edge_sequence() { sequence[edges]=0; return sequence; }
void record_edge(unsigned mode) {
    ++scope[mode];
    assert(edges<399 && mode<11);
    sequence[edges++]="GVCTRKEHSIO"[mode];
}
void flash_stage_b64(Flash::Params in, Flash::AuxParams,uint32_t* s,unsigned epoch) { assert(s && epoch==layer+1); p[layer]=in; }
void wo_stage_b64(Flash::Params,Wo wo,uint32_t* s,unsigned epoch) { assert(s && epoch==layer+1); w[layer++]=wo; }
uintptr_t* rows;
unsigned width,rank,projections,exps,gates,online_count,first_count,reuses,engram,full_c1,refreshes;
uintptr_t* row(int l) { return rows+l*width; }
uintptr_t* expert(int l) { return row(l)+kv::backbone::EXTRA_COUNT+30; }
unsigned engram_target() {
    unsigned target=(MEGA_V9_AHEAD ? !engram : engram) ? 14 : 1;
    assert(unsigned(layer)==(MEGA_V9_AHEAD ? 1u : target));
    return target;
}
void engram_mx_b64(kv::Table t,uintptr_t weight) {
    assert((layer==1 || layer==14) && t[kv::backbone::PROJ_SF]!=0);
    assert(weight==expert(engram_target())[40]);
    assert(t[kv::backbone::EPROJ]==row(engram_target())[kv::backbone::EPROJ]);
#ifdef MEGA_TPOT41_B64
    if (numeric) {
        uintptr_t args[]={t[kv::backbone::EMB],t[kv::backbone::EPROJ],weight,t[kv::backbone::EMB_SF]};
        numeric(2,engram_target(),args);
    }
#endif
    ++engram;
}
template<unsigned N,unsigned K>
void project_b64(const C2Args& a) {
    auto t=row(layer);
    assert(a.weight.stride_outer==K && a.projection.stride_outer==N);
    if constexpr(N==25600) {
        assert((layer==1 || layer==14) && K==6144);
        assert(a.x.addr==row(engram_target())[kv::backbone::EMB] && a.weight.addr==expert(engram_target())[40]);
        assert(a.projection.addr==row(engram_target())[kv::backbone::EPROJ]);
#ifdef MEGA_TPOT41_B64
        if (numeric) {
            uintptr_t args[]={a.x.addr,a.projection.addr,a.weight.addr,0};
            numeric(2,engram_target(),args);
        }
#endif
        ++engram;
    } else {
        assert(a.x.addr==expert(layer)[33] && K==5120);
        if (N==544) {assert(layer==20); ++full_c1;}
        else {assert(N==32 && layer>=24 && layer%4==0); ++refreshes;}
    }
}
template<bool First> void sparse_b64(const ScoreArgs& s,kv::Table t) {
    assert(t[kv::INDEX_K]==row(20)[kv::INDEX_K] && t[kv::backbone::COMPACT]==row(20)[kv::backbone::COMPACT]);
    assert(s.cache.addr==t[kv::INDEX_K]);
    if (First) {assert(layer==24); ++first_count;}
    else {assert(layer==28 || layer==32 || layer==36); ++reuses;}
}
void index_score_online(const ScoreArgs& s,uint16_t* peaks=nullptr) {
    if (layer==20) {
        assert(MEGA_V9_PEAKS && uintptr_t(peaks)==row(20)[kv::LOGITS]);
        assert(s.logits.addr!=uintptr_t(peaks));
        return;
    }
    assert(!peaks);
    assert(layer==2 || layer==8 || layer==14);
    assert(s.cache.addr==row(layer)[kv::INDEX_K]);
    ++online_count;
}
template<bool Row> void hc_b64(const HC& h,uint32_t* slots=nullptr,unsigned epoch=0) {
    assert(uintptr_t(slots)==row(layer)[kv::READ_IDS] && epoch==layer+1);
    assert(!Row && projections==layer && exps==layer);
    auto v=expert(layer);
    bool inject=layer==1 || layer==14;
    assert(h.gm_layer_input.addr==(layer && !inject ? expert(layer-1)[10] : v[39]));
    assert(h.gm_residual.addr==(inject ? row(layer)[kv::backbone::MATERIAL] : layer ? expert(layer-1)[19] : v[35]));
    assert(h.gm_post_mix.addr==(layer && !inject ? expert(layer-1)[21] : v[37]));
    assert(h.gm_comb_res_mix.addr==(layer && !inject ? expert(layer-1)[22] : v[38]));
    assert(h.gm_shifted_prev_mix.addr==(layer ? expert(layer-1)[20] : v[36]));
    assert(h.gm_fn.addr==v[25] && h.norm_args.new_residual.addr==v[29]);
    assert(h.mix_args.new_prev_mix.addr==v[30] && h.mix_args.new_post_mix.addr==v[31]);
    assert(h.mix_args.new_comb_res_mix.addr==v[32]);
    assert(h.norm_args.y_bf16.addr==v[33] && h.norm_args.y_fp8.addr==row(layer)[kv::backbone::EXTRA_COUNT]);
#ifdef MEGA_TPOT41_B64
    numeric_hc(0,layer,h);
#endif
    ++projections;
}
void hc_expert_b64(const PodHC& h,uint32_t* s=nullptr,unsigned epoch=0) {
    if (MEGA_V10_HC) assert(uintptr_t(s)==row(exps)[kv::READ_IDS] && epoch==exps+1);
    auto v=expert(exps);
    assert(layer==exps+1 && h.gm_layer_input.addr==uintptr_t(w[exps].y));
    assert(h.gm_residual.addr==v[29] && h.gm_shifted_prev_mix.addr==v[30]);
    assert(h.gm_post_mix.addr==v[31] && h.gm_comb_res_mix.addr==v[32]);
    assert(h.norm_args.new_residual.addr==v[19] && h.gm_fn.addr==v[15]);
    assert(h.mix_args.new_prev_mix.addr==v[20] && h.mix_args.new_post_mix.addr==v[21]);
    assert(h.mix_args.new_comb_res_mix.addr==v[22]);
    const auto& n=h.norm_args;
    assert(n.y_bf16.addr==v[23] && n.y_sf_stride==80 && n.y_fp8_sf_stride==80);
    assert(n.y_fp4.addr==v[0]+pod64.x_A4.offset && n.y_sf.addr==v[0]+pod64.x_A4_sf.offset);
    assert(n.y_fp8.addr==v[0]+pod64.input.acts.data.offset);
    assert(n.y_fp8_sf.addr==v[0]+pod64.input.acts.sf.offset);
#ifdef MEGA_TPOT41_B64
    numeric_hc(1,exps,h);
#endif
}
template<bool Bias> void gate_b64(const Gate& g,uint32_t* ready=nullptr,unsigned epoch=0) {
    if (MEGA_V9_SYNC>=2) assert(epoch==gates+1 && uintptr_t(ready)==row(0)[kv::READ_IDS]);
    else assert(!ready);
    auto v=expert(gates);
    assert(Bias && g.gm_a.addr==v[23] && g.gm_b.addr==v[12] && g.gate.ep_rank==rank);
    assert(uintptr_t(g.gate.topk_idx)==v[0]+pod64.input.topk_idx.offset);
    assert(uintptr_t(g.gate.topk_weights)==v[0]+pod64.input.topk_weights.offset);
    ++gates;
}
template<bool Rms> void ep8_w4a4(bfloat16_t* out,int32_t* stats,const pod::layout::Weights& wt,
    unsigned valid,float clamp,const pod::layout::SymBuffer& sym,bfloat16_t*,float) {
    auto v=expert(exps);
    assert(gates==exps+1 && !Rms && valid==64 && sym.rank_idx==rank && sym.base==int64_t(v[0]) && clamp==10.f);
    assert(uintptr_t(sym.offsets)==v[1]);
    assert(uintptr_t(out)==v[10] && uintptr_t(stats)==v[11]);
    assert(uintptr_t(wt.l1.data)==v[2] && uintptr_t(wt.shared_l2.sf)==v[9]);
#ifdef MEGA_TPOT41_B64
    if (numeric) {
        uintptr_t args[]={uintptr_t(out)};
        numeric(3,exps,args);
    }
#endif
    ++exps;
}
}
