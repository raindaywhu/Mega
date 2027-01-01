#pragma once
namespace mega::v41 {
inline void bind_flash(void** t, aclrtStream stream, Flash::Params& p, Flash::AuxParams& aux, Wo& wo) {

    p.b = 64;
    p.s_q = p.h_kv = 1;
    p.h_q = 64;
    p.d_qk = p.d_v = 512;
    p.sm_scale = 0.04419417382415922f;
    p.sm_scale_div_log2 = p.sm_scale * 1.4426950408889634f;
    p.num_blocks = 64;
    p.page_block_size = p.topk = 128;
    p.model_type = ModelType::V41;
    p.extra_model_type = ModelType::V41_FP4;
    p.q = static_cast<bf16*>(t[0]);
    p.kv = static_cast<bf16*>(t[1]);
    p.indices = static_cast<int*>(t[2]);
    p.attn_sink = static_cast<float*>(t[3]);
    p.lse = static_cast<float*>(t[4]);
    p.extra_num_blocks = 16;
    p.extra_page_block_size = 64;
    p.extra_topk = 512;
    p.extra_kv = static_cast<bf16*>(t[5]);
    p.extra_indices = static_cast<int*>(t[6]);
    p.stride_q_b = 64 * 512;
    p.stride_q_h_q = p.stride_q_s_q = 512;
    p.stride_kv_block = 128 * 528;
    p.stride_kv_row = 528;
    p.stride_indices_b = p.stride_indices_s_q = 128;
    p.stride_lse_b = p.stride_lse_s_q = 64;
    p.stride_extra_kv_block = 64 * 288;
    p.stride_extra_kv_row = 288;
    p.stride_extra_indices_b = p.stride_extra_indices_s_q = 512;
    p.num_sm = 32;
    p.stream = stream;
    p.token_positions = static_cast<uint32_t*>(t[7]);
    p.cos_sin_cache = static_cast<float*>(t[8]);
    p.rope_dim = 64;
    p.n_wv_group = p.wv_group_size = 8;
    p.num_per_channels = 32;
    p.use_tma_aligned_col_major_sf = p.round_sf = p.use_packed_ue8m0 = true;
    p.out_fp8 = static_cast<fp8_e4m3*>(t[9]);
    p.out_sf = static_cast<uint32_t*>(t[10]);
    p.stride_out_sf_wv_group = 64 * 64;
    p.stride_out_sf_head_dim = 64;
    p.out_sf_scratchpad = static_cast<uint8_t*>(t[11]);

    aux.page_block_size_fast_div_mod = FastDivMod(p.page_block_size);
    aux.extra_page_block_size_fast_div_mod = FastDivMod(p.extra_page_block_size);

    wo.wv = static_cast<fp8_e4m3*>(t[12]);
    wo.wv_sf = static_cast<int16_t*>(t[13]);
    wo.o = static_cast<fp8_e4m3*>(t[14]);
    wo.o_sf = static_cast<int16_t*>(t[15]);
    wo.mid = static_cast<fp8_e4m3*>(t[16]);
    wo.mid_sf = static_cast<int16_t*>(t[17]);
    wo.y = static_cast<bf16*>(t[18]);
    p.extra_topk_length = static_cast<int*>(t[19]);
}
} // namespace mega::v41
