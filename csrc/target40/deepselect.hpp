#pragma once
// Separate control only. DeepSelect returns an unordered valid set and
// may choose different equal-score IDs. Never publish those IDs to Flash.
#define DEEP_SELECT_IS_BUILD_ON_ASCEND
#include <deepselect/kernel_body.h>

namespace mega::v41 {
__aicore__ inline void deepselect_b64(__gm__ bfloat16_t* scores,__gm__ uint32_t* length,
                                      __gm__ int32_t* ids,unsigned stride) {
    using namespace topk_select_ascend;
    constexpr Config cfg{512,false};
    const uint32_t b=asc_get_block_idx()*2+asc_get_sub_block_id();
    RowArgs row{scores+b*stride,nullptr,ids+b*512,0,length[b],512,false,false,-1,0};
    if (row.valid_len<=SHORT_LONG_SEQ_SPLIT_POINT<cfg>)
        Kernel<cfg,SHORT_SEQ_ALGO<cfg>>::run(row);
    else Kernel<cfg,LONG_SEQ_ALGO<cfg>>::run(row);
}
} // namespace mega::v41
