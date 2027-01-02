// Included in DeepGEMM's AIC Wv M loop, before its original K loop.
// The AIV weight stream, epilogue and the full M64 O projection are unchanged.
// In steady state two M32 consumers share four N128 x K128 FP8 B tiles in L0B.
// v12 optionally keeps the first 2 or 4 K256 weights in L1 for both halves.
// This spends another L1->L0B copy for each early tile, never a GM reload.
// The event chain indexed by K128 serializes both N and M reuses, including
// the last upper-half MAD before the next K256 overwrites its B and MX.
static_assert(BLOCK_M==64 && kSingleMBlock && kAIVStreamsWv);
static_assert(BLOCK_K==256 && MAD_K==128 && BLOCK_N_WV==256 && MAD_N_WV==128);
static_assert(kNumL0Stages==2 && kNumWvKBlocks==16 && kNumL1StagesWv==4);
static_assert(l0b_wv.offset(4)<=L0BSizeBytes);
constexpr uint32_t rows=32;
constexpr l0c_ptr<float> acc(rows,MAD_N_WV);
constexpr ub_ptr<bfloat16_t> dst(rows,MAD_N_WV,ub_epi_bf16.addr);
static_assert(acc.offset(4)==l0c_wv.offset(2) && dst.offset(2)==ub_epi_bf16.offset(1));
#if MEGA_V12_LEAD
constexpr unsigned lead=MEGA_V12_LEAD;
#else
constexpr unsigned lead=0;
#endif
static_assert(lead<=kNumL1StagesWv && lead<=kNumWvSFKBlocks);
// AIVs may stall on the fifth B slot, but no fifth slot or epilogue credit
// is needed to retire the first four. Keep ascending K for every C tile.
#pragma unroll 1
for (uint32_t step=0; step<2*kNumWvKBlocks; ++step) {
    const bool early=step<2*lead;
    const unsigned part=early ? unsigned(step>=lead) : step%2;
    const unsigned kb=early ? step-part*lead : step/2;
    const unsigned ls=kb%kNumL1StagesWv, sk=kb%kNumWvSFKBlocks;
    const unsigned ss=kb/kNumWvSFKBlocks%kNumWvSFStages;
    const bool last=kb+1==kNumWvKBlocks;
    if (!part) wait<PIPE_MTE1, PIPE_MTE2>(kWvL1Empty,ls);
    if (!sk && !part) {
        wait<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty,ss);
        copy_gm_to_l1_mx(l1_sfb_wv[ss],sfb_wv.index(0,kb*kBlockSFK),BLOCK_N_WV,kChunkWvSFK,kL2CtrlB);
    }
    // Split only the initial window (K0 for v11). Keep native M64 NZ
    // pitches in L1. FP8 rows and the MX planes use different offsets.
    if (!kb)
        ::mega::v41::v10::await(mega_slots,::mega::v41::v10::Scale+2*part,2,1,mega_epoch);
    if (early || !kb || !part) {
        const unsigned m=part*rows, nr=(early || !kb) ? rows : BLOCK_M;
        copy_gm_to_l1(l1a_wv[ls].offset_bytes(m*kDataBlockBytes),
                      a_wv.index(m,kb*BLOCK_K),nr,BLOCK_K,kL2CtrlA);
        if (!sk)
            copy_gm_to_l1_mx(l1_sfa_wv[ss].offset_bytes(m*kChunkWvSFK*sizeof(int16_t)),
                             sfa_wv.index(m,kb*kBlockSFK),nr,kChunkWvSFK,kL2CtrlA);
        // The token covers both this activation and the preceding scales.
        notify<PIPE_MTE2, PIPE_MTE1>(kWvL1Full,ls);
        wait<PIPE_MTE2, PIPE_MTE1>(kWvL1Full,ls);
    }
    if (last && !part) {
        copy_gm_to_l1_mx(l1_sfb_o,gm_sfb_o.index(o_n_idx,0),BLOCK_N_O,kOShapeSFK,kL2CtrlB);
        notify<PIPE_MTE2, PIPE_MTE1>(kOSFBFull);
    }
    for (unsigned n=0; n<2; ++n) {
        auto c=acc[2*n+part];
        if (!part) {
            wait_intra_block(PIPE_MTE1,n,kWvL1BSlotBase+ls);
            if(last) wait_mid_stage.template operator()<PIPE_FIX>(kWvEpilogueSlot,n);
        }
        for (unsigned i=0; i<2; ++i) {
            auto a=l0a[i].as_mad_aligned(rows,MAD_K);
            auto b=l0b_wv[2*n+i];
            const uint16_t s=sk*kBlockSFK+i*MAD_K/MX_SF_DIVISOR;
            wait<PIPE_M, PIPE_MTE1>(kL0Empty,i);
            if (!n) {
                copy_l1_to_l0a(a,l1a_wv[ls],part*rows,i*MAD_K);
                copy_l1_to_l0a_mx(a,l1_sfa_wv[ss],part*rows,s,MAD_K);
            }
            if (!part || early) {
                copy_l1_to_l0b(b,l1b_wv[ls],n*MAD_N_WV,i*MAD_K);
                copy_l1_to_l0b_mx(b,l1_sfb_wv[ss],n*MAD_N_WV,s,MAD_K);
            }
            notify<PIPE_MTE1, PIPE_M>(kL0Full,i);
            wait<PIPE_MTE1, PIPE_M>(kL0Full,i);
            mad(c,a,b,rows,MAD_N_WV,MAD_K,
                last && i ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                !kb && !i);
            notify<PIPE_M, PIPE_MTE1>(kL0Empty,i);
        }
        // Release only after the final L1 read by either half.
        if (part==unsigned(early)) set_intra_block(PIPE_MTE1,n,kWvL1BSlotBase+ls);
        if (last) {
            copy_l0c_to_ub(dst[part],c,rows,MAD_N_WV,asc_dual_dst_mode::DUAL_DST_DISABLE,n);
            if (part) set_intra_block(PIPE_FIX,n,kWvEpilogueSlot);
        }
    }
    if (!part) continue;
    notify<PIPE_MTE1, PIPE_MTE2>(kWvL1Empty,ls);
    if(sk+1==kNumWvSFKBlocks) notify<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty,ss);
}
