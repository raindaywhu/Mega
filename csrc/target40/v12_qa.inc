// Initial N wave only. Both N=32768 and N=36864 keep M64 MAD and
// the original 5 ascending K256 blocks. Later waves reuse this L1 image.
static_assert(BLOCK_M==64 && BLOCK_K==256 && kNumKBlocks==5 && kSingleMBlock);
static_assert(kBlockSFK==4 && kRemainingSFK==16 && kShapeSFK==20);
if (!k_block_idx) wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty,sf_stage_idx);
else wait_intra_block(PIPE_FIX,0,kQReadyEvent); // consume local final credit once
for (unsigned stripe=0;stripe<4;++stripe) {
    const unsigned row=16*stripe;
    ::mega::v41::v12::qa_read(mega_slots,stripe,k_block_idx,mega_epoch);
    // NZ activation rows within each K32 fragment. Keep the 64-row pitch.
    copy_gm_to_l1<true>(l1a[k_block_idx].offset_bytes(row*kDataBlockBytes),
                        gm_a.index(k_idx,uint64_t(row)*kDataBlockBytes),16,BLOCK_K,kL2CtrlA,1,shape_m);
    // MX is split in GM, packed by M16 x K-pair into one L1 tensor.
    const unsigned dst=row*kShapeSFK*sizeof(int16_t)+k_block_idx*kBlockSFK*kDataBlockBytes;
    auto sf=l1_sfa[m_sf_stage_idx].offset_bytes(dst);
    if (!k_block_idx)
        copy_gm_to_l1_mx(sf,gm_sfa_first.index(row,0),16,kBlockSFK,kL2CtrlA);
    else
        copy_gm_to_l1_mx(sf,gm_sfa_remaining.index(row,0),16,kRemainingSFK,kL2CtrlA);
}
notify<PIPE_MTE2, PIPE_MTE1>(kL1Full,l1_stage_idx);
if (!k_block_idx) notify<PIPE_MTE2, PIPE_MTE1>(kSFFull,sf_stage_idx);
else notify<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
