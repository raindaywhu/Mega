// Only the host ABI replay includes these hooks. The caller owns all buffers
// and resolves HC addresses against its locally packed CPU tensors.
using HostStage = void(*)(unsigned,unsigned,const uintptr_t*);
static HostStage numeric=nullptr;
extern "C" void set_numeric(HostStage fn) { numeric=fn; }

template<class Args> void numeric_hc(unsigned kind,unsigned l,const Args& h) {
    if (!numeric) return;
    uintptr_t bindings[]={h.gm_layer_input.addr,h.gm_residual.addr,h.gm_shifted_prev_mix.addr,
        h.gm_post_mix.addr,h.gm_comb_res_mix.addr,h.norm_args.new_residual.addr,
        h.mix_args.new_prev_mix.addr,h.mix_args.new_post_mix.addr,h.mix_args.new_comb_res_mix.addr,
        h.norm_args.y_bf16.addr,h.gm_fn.addr};
    numeric(kind,l,bindings);
}

// Keep the real per-row VF arithmetic and the arguments passed by the
// generated target loop. Only the host scratch space and row loop differ.
namespace numeric_vf {
using namespace mega::v41::kv;
using namespace mega::v41::kv::backbone;
inline void run(Table t,unsigned,unsigned slot,unsigned*) {
    unsigned tmp[24];
    for(unsigned b=0;b<64;++b) lookup(t,b,slot,tmp);
}
inline void run(Table t,unsigned,BF h,BF x,FP post,FP comb,float*) {
    float tmp[5888];
    for(unsigned b=0;b<64;++b) inject(t,b,h,x,post,comb,tmp);
}
inline void run(Table t,unsigned,BF h,BF x,FP pre,FP post,FP comb,float*) {
    float tmp[5888];
    for(unsigned b=0;b<64;++b) collapse(t,b,h,x,pre,post,comb,tmp);
}
template<auto VF, auto Match, class... Args> void dispatch(Args... args) {
    if constexpr (std::is_same_v<decltype(VF),decltype(Match)>)
        if constexpr (VF==Match) run(args...);
}
}
