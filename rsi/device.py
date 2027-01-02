"""Build a versioned device include tree from upstream.py's verified source bank.

No git commands, upstream scripts, or symlinks are needed on the server.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import tempfile
from pathlib import Path

if __package__:
    from . import upstream
else:
    import upstream

PINS = upstream.PINS
ROOT = "build/reuse"
DG_ROOT = "deep_gemm/include/deep_gemm/"
FLASH_ROOT = "csrc/ascend_kernels/prefill/sparse/"
KV_ROOT = "csrc/attention/kv_compress_epilog_v2/op_kernel/"
SPECS = {
    "experimental/v41f_qkv_lora.hpp": ("v41f_qkv_lora_kernel", "QKVLoRAArgs"),
    "experimental/v41f_wv_o_proj.hpp": ("v41f_wv_o_proj_kernel", "WvOProjArgs"),
    "mega_mhc.hpp": ("mega_mhc_kernel", "KernelArgs"),
    "mega_gate.hpp": ("mega_gate_impl", "layout::KernelArgs<bfloat16_t>"),
    "mega_moe.hpp": ("mega_moe_impl", None),
}


def once(text, needle, replacement):
    if text.count(needle) != 1:
        raise ValueError("unexpected source for " + needle)
    return text.replace(needle, replacement)


# Explicit optional operands preserve the standalone diagnostics in the same TU.
# Only decode40 passes non-null storage. The preprocessor also removes the
# branches from v9 controls and unrelated standalone entry points.
TILE_ARGS = ", __gm__ uint32_t* mega_slots=nullptr, uint32_t mega_epoch=0"


def qkv_tiles(src):
    src = once(
        src,
        "uint32_t shape_m, uint32_t x_sf_stride\n) {",
        "uint32_t shape_m, uint32_t x_sf_stride" + TILE_ARGS + "\n) {",
    )
    src = once(
        src,
        "float eps_hi, float eps_lo\n) {\n    static_assert(kSingleMBlock or BLOCK_M == 256);",
        "float eps_hi, float eps_lo, bool mega_heads=false\n) {\n    static_assert(kSingleMBlock or BLOCK_M == 256);",
    )
    src = once(src, "const QKVLoRAArgs& layer_args)", "const QKVLoRAArgs& layer_args" + TILE_ARGS + ")")
    src = once(
        src,
        "wa_sf, qkv, shape_m, x_sf_stride);",
        "wa_sf, qkv, shape_m, x_sf_stride, mega_slots, mega_epoch);",
    )
    src = once(
        src,
        "cache_page_stride_bytes, eps_hi, eps_lo);",
        "cache_page_stride_bytes, eps_hi, eps_lo, mega_slots && SHAPE_N==32768);",
    )
    marker = "                // Load data and 4-block scale chunks from GM to L1"
    src = once(
        src,
        marker,
        """#if MEGA_V10_HC >= 2
                // X and its column SF are published together. Each scale load
                // covers four K256 tiles across all eight M8 producers.
                if (mega_slots && mega_epoch>1 && l1_stage_idx==0)
                    ::mega::v41::v10::await(mega_slots,::mega::v41::v10::Input+k_idx/1024,8,5,mega_epoch);
#endif
"""
        + marker,
    )
    marker = "                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);\n            }\n        }\n        wait_intra_block(PIPE_MTE1, 0, kWeightDrainEvent);"
    return once(
        src,
        marker,
        """#if MEGA_V10_Q
                // One head/core for each N wave. Publish FIX completion
                // without waiting on the Q producer's critical path.
                if (mega_heads) {
                    static_assert(BLOCK_N==512 && kNumAICores==32);
#if MEGA_V10_Q == 2
                    if (n_base==0) asc_sync_inter_arrive(PIPE_FIX,8);
#endif
                    if (n_base==16384) asc_sync_inter_arrive(PIPE_FIX,9);
                }
#endif
"""
        + marker,
    )


def wo_tiles(src):
    src = once(src, "const WvOProjArgs& layer_args)", "const WvOProjArgs& layer_args" + TILE_ARGS + ")")
    # The pinned multi-M implementation already iterates and retires each
    # epilogue tile. Select its AIC weight stream for two M32 tiles too.
    src = once(
        src,
        "constexpr bool kAIVStreamsWv = BLOCK_M <= 128;",
        "constexpr bool kAIVStreamsWv = kSingleMBlock && BLOCK_M <= 128;",
    )
    marker = "                copy_gm_to_l1(l1a_wv[l1_stage_idx], a_wv.index(0, k_idx), actual_m, BLOCK_K, kL2CtrlA);"
    return once(
        src,
        marker,
        """#if MEGA_V10_W
                // AIV may already stage independent Wv weights. Block the
                // first activation and SF read only on the current M tile.
                if (mega_slots && k_block_idx==0) {
                    static_assert(BLOCK_M==64 || (BLOCK_M==32 && !kSingleMBlock));
                    ::mega::v41::v10::await(mega_slots,::mega::v41::v10::Scale+m_idx/16,BLOCK_M/16,1,mega_epoch);
                }
#endif
"""
        + marker,
    )


def hc_tiles(src):
    src = once(
        src,
        "mega_mhc_dual_stage(const KernelArgs& layer_args)",
        "mega_mhc_dual_stage(const KernelArgs& layer_args" + TILE_ARGS + ")",
    )
    marker = "            asc_lock(PIPE_MTE2, kUBXBufOffset + stage_idx);"
    return once(
        src,
        marker,
        """#if MEGA_V10_HC
            // The first X prefetch in this split is h_begin_idx. Four
            // adjacent N160 producers cover the full H640 interval.
            static_assert(kHiddenPerSplit==640 && BLOCK_H==128);
            if (mega_slots && h_idx==h_begin_idx)
                ::mega::v41::v10::await(mega_slots,::mega::v41::v10::Output+h_begin_idx/160,4,1,mega_epoch);
#endif
"""
        + marker,
    )


def flash_config(src):
    marker = "sparse_attn_fwd_kernel_devfunc(const Params params, const AuxParams aux_params"
    return once(src, marker + ");", marker + TILE_ARGS + ");")


def flash_tiles(src):
    src = once(
        src,
        '#include "config.h"',
        """#include "config.h"
#ifdef MEGA_BACKBONE
#include <utils/debug/asc_assert.h>
#include "target40/v12.hpp"
#endif""",
    )
    marker = "sparse_attn_fwd_kernel_devfunc(const Params params, const AuxParams aux_params"
    src = once(src, marker + ") {", marker + TILE_ARGS.replace("=nullptr", "").replace("=0", "") + ") {")
    marker = "        return _get_outer_loop_args(0u, (uint32_t)get_block_idx() / NUM_HEAD_SPLITS);"
    src = once(
        src,
        marker,
        """#if MEGA_V10_Q || MEGA_V10_W
        if (mega_slots) return _get_outer_loop_args(0u,2u*(uint32_t)get_block_idx());
#endif
"""
        + marker,
    )
    marker = "        uint32_t nxt_s_q_idx = cur_job.batch_or_s_q_idx + Q_TOKENS_PER_JOB_STEP;"
    if src.count(marker) != 2:
        raise ValueError("unexpected Flash decode iterator")
    src = src.replace(
        marker,
        marker
        + """
#if MEGA_V10_Q || MEGA_V10_W
        if (mega_slots) nxt_s_q_idx=cur_job.job_idx==0 ? cur_job.batch_or_s_q_idx+1 : total_q;
#endif""",
    )
    for half, buf in enumerate(("lo", "hi")):
        marker = f"            asc_copy_gm2l1_nd2nz(\n                l1_q_buf_{buf} +"
        wait = (
            "#if MEGA_V10_Q == 2\n                asc_sync_inter_wait(PIPE_MTE2,8);\n#else\n                asc_sync_inter_wait(PIPE_MTE2,9);\n#endif"
            if not half
            else "                asc_sync_inter_wait(PIPE_MTE2,9);"
        )
        src = once(
            src,
            marker,
            ("#if MEGA_V10_Q" if not half else "#if MEGA_V10_Q == 2")
            + """
            if (mega_slots && args.job_idx==0 && params.stride_q_b==32768) {
"""
            + wait
            + """
            }
#endif
"""
            + marker,
        )
    marker = "                            asc_sync_inter_arrive(PIPE_MTE3, InterCoreFlags::SYNC_BEFORE_SF_TRANSPOSE);"
    if src.count(marker) != 2:
        raise ValueError("unexpected Flash transpose producers")
    src = src.replace(
        marker,
        """#if MEGA_V10_W
                            if (!mega_slots)
#endif
"""
        + marker,
    )
    marker = "            asc_sync_inter_wait(PIPE_MTE2, InterCoreFlags::SYNC_BEFORE_SF_TRANSPOSE);"
    src = once(
        src,
        marker,
        """            uint32_t mega_row=(get_block_idx()*2 + get_subblockid()) * NUM_Q_TOKENS_PER_SF_TRANSPOSE;
#if MEGA_V10_W
            static_assert(NUM_Q_TOKENS_PER_SF_TRANSPOSE==16 && H_Q==64 && MMA_M_PER_V==32);
            if (mega_slots)
                mega_row=::mega::v41::v10::transpose_start(mega_slots,mega_epoch);
            else
#endif
"""
        + marker,
    )
    src = once(
        src,
        "for (uint32_t s_q_idx = (get_block_idx()*2 + get_subblockid()) * NUM_Q_TOKENS_PER_SF_TRANSPOSE;",
        "for (uint32_t s_q_idx = mega_row;",
    )
    marker = "                rls_buf(PIPE_MTE3, SF_BUF_START_IDX + cur_buf_idx, false);"
    return once(
        src,
        marker,
        marker
        + """
#if MEGA_V10_W
                if (mega_slots) ::mega::v41::v10::transpose_done(mega_slots,mega_epoch,s_q_idx);
#endif""",
    )


def hc_internal(src, pod):
    """Both HC specializations have one complete B64 chunk and M8 readers."""
    if not pod:
        marker = "mega_mhc_kernel_stage(const KernelArgs& layer_args)"
        src = once(src, marker, marker[:-1] + TILE_ARGS + ")")
    # POD and non-POD have the same protocol, even if comments diverge.
    norm = "            if (m_block_base_idx + kNumMBlocksPerChunk >= num_m_blocks)\n                asc_sync_inter_arrive(PIPE_MTE3, kFFTSChunkFlagOffset + kNumChunkStages);"
    src = once(
        src,
        norm,
        """#if MEGA_V11_HC
            if (!mega_joint)
#endif
"""
        + norm,
    )
    marker = "        uint32_t chunk_stage_idx = 0;"
    base = "Expert" if pod else "Attn"
    src = once(
        src,
        marker,
        marker
        + """
#if MEGA_V11_HC
        static_assert(BLOCK_M==16 && SUB_BLOCK_M==8 && kEpilogueBlockM==8 &&
                      kMixOnTailAIVs && kFullMBlocks && kNumKSplits==8 &&
                      kNumAICoresPerSplit==4 && NORM_BLOCK_H==1024 && SHAPE_H==5120 &&
                      kNumMBlocksPerChunk*BLOCK_M>=64);
        const bool mega_joint=mega_slots && shape_m==64;
        const bool mega_rows=mega_joint && MEGA_V11_HC==2 && """
        + ("true" if pod else "mega_epoch>1")
        + """;
#endif""",
    )
    marker = "            asc_sync_inter_arrive(PIPE_MTE3, kFFTSChunkFlagOffset + chunk_stage_idx);"
    src = once(
        src,
        marker,
        """#if MEGA_V11_HC
            if (!mega_rows)
#endif
"""
        + marker,
    )
    marker = "        epilogue.drain_steps();"
    return once(
        src,
        marker,
        """#if MEGA_V11_HC
        if (mega_joint) {
            if (mega_rows)
                ::mega::v41::v11::hc_rows<::mega::v41::v11::"""
        + base
        + """>(mega_slots,mega_epoch);
            else
                asc_sync_inter_wait(PIPE_MTE2,kFFTSChunkFlagOffset);
            epilogue.norm_quant.prepare(kNumEpilogueMBlocksPerChunk);
            epilogue.norm_quant.drain();
            epilogue.mix.prepare(kNumEpilogueMBlocksPerChunk);
            epilogue.mix.drain();
        } else
#endif
"""
        + marker,
    )


def qkv_internal(src):
    src = once(src, "bool mega_heads=false\n) {", "bool mega_heads=false" + TILE_ARGS + "\n) {")
    src = once(
        src, "mega_slots && SHAPE_N==32768);", "mega_slots && SHAPE_N==32768, mega_slots, mega_epoch);"
    )
    marker = "        uint32_t m_block_idx, n_block_idx, sf_stage_idx = 0, l0_stage_idx = 0;"
    src = once(
        src,
        marker,
        marker
        + """
#if MEGA_V11_QKV == 2
        static_assert(kSingleMBlock && BLOCK_M==64 && BLOCK_N==64 && kQKVDim==1792 && kQLoraDim==1280);
        unsigned mega_column=28;
#endif""",
    )
    marker = "            const auto sfb = gm_sfb.index(n_idx, 0);"
    src = once(
        src,
        marker,
        marker
        + """
#if MEGA_V11_QKV == 2
            // Use the scheduler's actual N, not the physical core ID.
            mega_column=n_idx/BLOCK_N;
#endif""",
    )
    marker = "        asc_sync_inter_arrive(PIPE_FIX, 0);\n        asc_sync_inter_wait(PIPE_FIX, 0);"
    src = once(
        src,
        marker,
        """#if MEGA_V11_QKV == 2
        if (mega_slots) {
            if (mega_column<28)
                ::mega::v41::v11::down_done(mega_slots,mega_column,mega_epoch);
        } else
#endif
        {
"""
        + marker
        + """
        }""",
    )
    marker = "            wait_intra_block(PIPE_MTE2, subblock_idx, kQKVReadyEvent);"
    src = once(
        src,
        marker,
        marker
        + """
#if MEGA_V11_QKV == 2
            if (mega_slots)
                ::mega::v41::v11::down_read(mega_slots,subblock_idx,mega_epoch);
#endif""",
    )
    # Remove the matching intra-team credit as well. Both AIV branches
    # (populated and empty) must retain that credit in the diagnostics.
    early = "set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);"
    if src.count(early) != 2:
        raise ValueError("unexpected Q first-slice producers")
    src = src.replace(
        early,
        """
#if MEGA_V11_QKV
                        if (!mega_slots)
#endif
                        """
        + early,
    )
    marker = "        wait_intra_block(PIPE_FIX, 0, kQFirstReadyEvent);"
    src = once(
        src,
        marker,
        """#if MEGA_V11_QKV
        if (!mega_slots)
#endif
"""
        + marker,
    )
    marker = "        asc_sync_inter_arrive(PIPE_FIX, 1);"
    src = once(
        src,
        marker,
        """#if MEGA_V11_QKV
        if (!mega_slots)
#endif
"""
        + marker,
    )
    marker = "        asc_sync_inter_wait(PIPE_MTE2, 1);"
    src = once(
        src,
        marker,
        """#if MEGA_V11_QKV
        if (mega_slots) asc_sync_inter_wait(PIPE_MTE2, 2);
        else
#endif
"""
        + marker,
    )
    marker = "                    if (m_idx == 0 and first_n and k_block_idx == 1)\n                        asc_sync_inter_wait(PIPE_MTE2, 2);"
    return once(
        src,
        marker,
        """#if MEGA_V11_QKV
                    if (!mega_slots)
#endif
"""
        + marker,
    )


def wv_internal(src):
    marker = "            const auto sfa_wv = gm_sfa_wv.batch(group_idx).index(m_idx, 0);"
    src = once(
        src,
        marker,
        marker
        + """
#if MEGA_V11_WV == 1
            if constexpr (BLOCK_M==64 && kSingleMBlock) {
                if (mega_slots) {
#include "target40/v11_wv.inc"
                    continue;
                }
            }
#endif""",
    )
    # Alternate DMA-only control preserves the original 64-row MAD order.
    start = src.index("#if MEGA_V10_W")
    end = src.index("                if (m_tile_idx + 1 == num_m_tiles", start)
    body = src[start:end]
    if body.count("copy_gm_to_l1_mx(") != 2 or body.count("copy_gm_to_l1(") != 2:
        raise ValueError("unexpected Wv loads")
    return once(
        src,
        body,
        """#if MEGA_V11_WV == 2
                if (mega_slots && k_block_idx==0) {
                    static_assert(BLOCK_M==64 && kSingleMBlock && kAIVStreamsWv);
                    wait<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty,wv_sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfb_wv[wv_sf_stage_idx],sfb_wv.index(0,0),BLOCK_N_WV,kChunkWvSFK,kL2CtrlB);
                    for(unsigned h=0;h<2;++h) {
                        ::mega::v41::v10::await(mega_slots,::mega::v41::v10::Scale+2*h,2,1,mega_epoch);
                        copy_gm_to_l1(l1a_wv[l1_stage_idx].offset_bytes(h*32*kDataBlockBytes),
                                      a_wv.index(h*32,0),32,BLOCK_K,kL2CtrlA);
                        copy_gm_to_l1_mx(l1_sfa_wv[wv_sf_stage_idx].offset_bytes(h*32*kChunkWvSFK*sizeof(int16_t)),
                                         sfa_wv.index(h*32,0),32,kChunkWvSFK,kL2CtrlA);
                    }
                    notify<PIPE_MTE2, PIPE_MTE1>(kWvL1Full,l1_stage_idx);
                    notify<PIPE_MTE2, PIPE_MTE1>(kWvSFFull,wv_sf_stage_idx);
                } else
#endif
                {
"""
        + body
        + "                }\n",
    )


def qa_stripes(src):
    """Replace the final Q-A fence with four stripes per native K slice."""
    marker = "        wait_intra_block(PIPE_FIX, 0, kQReadyEvent);"
    start = src.index(marker)
    end = src.index("        uint32_t l1_stage_idx = 0, sf_stage_idx = 0;", start)
    old = src[start:end]
    if old.count("asc_sync_inter_arrive(PIPE_FIX, 2)") != 1:
        raise ValueError("Q-A completion drift")
    src = once(
        src,
        old,
        """#if MEGA_V12_QA
        if (!mega_slots)
#endif
        {
"""
        + old
        + "        }\n",
    )
    start = src.index(
        "                    if (first_n)\n                        copy_gm_to_l1<true>(l1a[k_block_idx]"
    )
    end = src.index("                    if (MAD_N == BLOCK_N or tile_n < BLOCK_N)", start)
    old = src[start:end]
    if old.count("copy_gm_to_l1_mx(") != 3 or old.count("notify<PIPE_MTE2, PIPE_MTE1>") != 3:
        raise ValueError("Q-A load drift")
    src = once(
        src,
        old,
        """#if MEGA_V12_QA
                    if (mega_slots && first_n && k_block_idx<2) {
#include "target40/v12_qa.inc"
                    } else
#endif
                    {
"""
        + old
        + "                    }\n",
    )
    marker = "            const uint32_t num_rows_per_core = ceil_div(kSingleMBlock ? shape_m : BLOCK_M, kNumAICores);"
    src = once(
        src,
        marker,
        """            const uint32_t num_rows_per_core =
#if MEGA_V12_QA == 2
                (mega_slots && kIsQ) ? 16u :
#endif
                ceil_div(kSingleMBlock ? shape_m : BLOCK_M, kNumAICores);""",
    )
    for idx, args in enumerate(("0, BLOCK_K", "BLOCK_K, kQLoraDim - BLOCK_K")):
        marker = f"                    store_q_slice({args});"
        src = once(
            src,
            marker,
            marker
            + f"""
#if MEGA_V12_QA
                    if (mega_slots) ::mega::v41::v12::qa_publish(mega_slots,core_idx,{idx},mega_epoch);
#endif""",
        )
    return src


def wo_ranges(src):
    """Step 0 is forwarded. Only import K ranges at their first use."""
    marker = "            wait_mid_stage.template operator()<PIPE_MTE2>(kMidStoredSlot, half_idx);"
    src = once(
        src,
        marker,
        """#if MEGA_V12_WO
            if (mega_slots) {
                static_assert(BLOCK_M==64 && kSingleMBlock && kNumOKBlocks==32 && !kSplitMidM);
                // Both local credits precede the publication of a complete K256.
                if (half_idx) return;
                wait_mid_stage.template operator()<PIPE_MTE2>(kMidStoredSlot,0);
                wait_mid_stage.template operator()<PIPE_MTE2>(kMidStoredSlot,1);
#if MEGA_V12_WO == 1
                asc_sync_inter_arrive(PIPE_MTE2,0);
                asc_sync_inter_wait(PIPE_MTE2,0);
#else
                ::mega::v41::v12::mid_publish(mega_slots,core_idx,mega_epoch);
                ::mega::v41::v12::mid_extend(mega_slots,core_idx,1,mega_epoch);
#endif
                return;
            }
#endif
"""
        + marker,
    )
    marker = "                    load_o_a(l1_stage_idx, k_block_idx, 0, BLOCK_K);"
    return once(
        src,
        marker,
        """#if MEGA_V12_WO == 2
                    if (mega_slots && !(step_idx & (step_idx-1)))
                        ::mega::v41::v12::mid_extend(mega_slots,core_idx,step_idx,mega_epoch);
#endif
"""
        + marker,
    )


def dg_stage(src, name, arg, repo="deepgemm"):
    # Keep upstream internal returns inside the new device function. Never
    # substitute these statements directly into the layer loop.
    prefix = "__global__ __mix__(1, 2) void " + name + "("
    stage = "__aicore__ inline void " + name + "_stage("
    if arg:
        src = once(src, prefix + arg + ")", stage + "const " + arg + "& layer_args)")
        src = once(src, "get_replicated_args<" + arg + ">()", "layer_args")
    else:
        src = once(src, prefix, stage)
    src = once(src, "    asc_init();", "    // Caller owns one-time initialization.")
    if name == "mega_mhc_kernel" and repo == "deepgemm":
        src = hc_internal(src, False)
    if name == "mega_gate_impl":
        src = once(
            src,
            stage + "const " + arg + "& layer_args)",
            stage + "const " + arg + "& layer_args, __gm__ uint32_t* ready=nullptr, uint32_t epoch=0)",
        )
        # Keep the original load order in all diagnostics. The backbone may
        # issue independent B loads before waiting for two 8-row A stripes.
        load_a = "                    copy_gm_to_l1(l1a[l1_stage_idx], a.index(0, k_idx), actual_m, actual_k, kL2CtrlA);"
        load_b = "                    copy_gm_to_l1(l1b[l1_stage_idx], b.index(0, k_idx), actual_n, actual_k, kL2CtrlB);"
        original = load_a + "\n" + load_b
        src = once(
            src,
            original,
            """#if defined(MEGA_BACKBONE) && MEGA_V9_SYNC>=2
                    static_assert(BLOCK_M==16 && BLOCK_K==256 && SHAPE_K==5120);
                    if (ready) {
    """
            + load_b
            + """
                        if (k_idx%1024==0) {
                            const auto start=uint64_t(asc_get_system_cycle());
                            for (uint32_t half_m=0; half_m<2; ++half_m) {
                                const uint32_t slot=(m_idx/8+half_m)*5+k_idx/1024;
                                while (asc_load_dev(ready+32*slot)!=epoch) {
                                    if (uint64_t(asc_get_system_cycle())-start>=60000000000ull) trap();
                                }
                            }
                            asc_sync_data_barrier(DSB_DDR);
                        }
    """
            + load_a
            + """
                    } else
#endif
                    {
"""
            + original
            + """
                    }""",
        )
    if name == "v41f_qkv_lora_kernel":
        src = qa_stripes(qkv_internal(qkv_tiles(src)))
    if name == "v41f_wv_o_proj_kernel":
        src = wo_ranges(wv_internal(wo_tiles(src)))
        # Separate both the host argument type and device constants/helpers.
        src = src.replace("deep_gemm::experimental", "deep_gemm::mega_wo")
    if any(key in src for key in ("__global__", "get_replicated_args<", "asc_init();", "<<<")):
        raise ValueError("residual launcher in " + name)
    return "// Local stage experiment. Modified from DeepGEMM-Ascend " + PINS[repo] + ".\n" + src


POD_STAGES = {"mega_mhc.hpp": "mega_mhc_dual_stage", "mega_moe.hpp": "mega_moe_a4_stage"}


def pod_route_guard(text, name, *, restore=False):
    """Stop before using a corrupt B64 raw route. Keep the original value and all waits."""
    if name == "comm/mega_moe.hpp":
        sites = (
            (
                "send",
                "token_topk_idx",
                "                const uint32_t weight_bits = *kWorkspace.input.topk_weights.",
            ),
            (
                "inverse",
                "token_metadata",
                "                const auto src_base = layout::SymBuffer::map(buffer, src_rank_idx, ub_offsets);",
            ),
        )
        printer, stop = "__asc_simt_vf::printf", "__trap"
    elif name == "mega_moe.hpp":
        sites = (
            (
                "pull",
                "token_metadata",
                "            const uint32_t src_token_idx = source_token(token_metadata);",
            ),
        )
        printer, stop = "__asc_aicore::printf", "trap"
    else:
        return text
    if not restore and "MEGA_EP8_ROUTE_OOB" in text:
        raise ValueError("duplicate route guard")
    for site, value, anchor in sites:
        indent = anchor[: len(anchor) - len(anchor.lstrip())]
        guard = f"""#if defined(MEGA_BACKBONE) && !MEGA_POD_PACKED_COMBINE && !MEGA_POD_COMBINE_URMA
{indent}if constexpr (!kLowLatency && kConfig.native_a4 && kConfig.num_ranks == 8 &&
{indent}              kConfig.num_experts == 384 && kConfig.num_shared_experts == 1 &&
{indent}              kConfig.num_max_tokens_per_rank == 64 && kConfig.num_topk == 6 &&
{indent}              kConfig.hidden == 5120 && kConfig.intermediate_hidden == 2304 &&
{indent}              kConfig.pod_union_sync == layout::PodUnionSync::kOff) {{
{indent}    if (static_cast<uint32_t>({value}) >= kConfig.num_max_tokens_per_rank * kConfig.num_topk) {{
{indent}        {printer}("MEGA_EP8_ROUTE_OOB site={site}\\n");
{indent}        {stop}();
{indent}        return;
{indent}    }}
{indent}}}
#endif
"""
        old, new = anchor, guard + anchor
        text = once(text, new, old) if restore else once(text, old, new)
    return text


def pod_reference_comm(text, name="comm/mega_moe.hpp"):
    """Restore only the exact diagnostic for existing locked line and hash checks."""
    if "MEGA_EP8_ROUTE_OOB" not in text:
        return text
    base = pod_route_guard(text, name, restore=True)
    if pod_route_guard(base, name) != text:
        raise ValueError("unexpected route guard")
    return base


def pod_header(src, name):
    # The upstream package build renames includes and C++ namespaces. Isolate
    # the JIT switches as well so A8 and A4 can coexist in one translation unit.
    if name in POD_STAGES:
        entry, arg = SPECS[name]
        src = dg_stage(src, entry, arg, "pod")
        src = once(src, entry + "_stage(", POD_STAGES[name] + "(")
    src = re.sub(r"\bdeep_gemm\b", "deep_gemm_pod", src)
    src = re.sub(r"\bDEEP_GEMM_(NATIVE_A4|COMBINE_URMA|PACKED_COMBINE)\b", r"MEGA_POD_\1", src)
    if name == "mega_mhc.hpp":
        src = hc_internal(hc_tiles(src), True)
    if name == "mega_moe.hpp":
        # Reuse the existing AIC join after both readers have retired.
        # Publish output stores too, before either AIV releases cleanup.
        src = once(
            src,
            "    // Handoff read retirement without waiting for the final output stores.",
            """#if defined(MEGA_BACKBONE) && MEGA_V9_SYNC==3
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
#endif""",
        )
        # Match the non-LL native branch of the pinned JIT including MTE combine.
        src = once(
            src,
            "#ifndef MEGA_POD_NATIVE_A4\n#define MEGA_POD_NATIVE_A4 0\n#endif",
            """
#if defined(MEGA_POD_NATIVE_A4) || defined(MEGA_POD_COMBINE_URMA) || defined(MEGA_POD_PACKED_COMBINE)
#error "POD A4 mode must be selected by the stage header"
#endif
#define MEGA_POD_NATIVE_A4 1
#define MEGA_POD_COMBINE_URMA 0
#define MEGA_POD_PACKED_COMBINE 0""",
        )
    return src


EXTRA = {
    "mqa_logits.hpp": ("mqa_logits_impl", "paged_mqa_logits_impl"),
    "paged_sparse_mqa_logits.hpp": ("paged_sparse_mqa_logits_impl",),
    "bf16_gemm.hpp": ("bf16_gemm_impl",),
    "fp8_gemm.hpp": ("fp8_gemm_impl",),
}


def explicit_stages(src, names):
    # These entry points already take normal arguments. Keep only the 1C2V
    # class of GEMM here. Pure-Cube dispatch needs a different participant plan.
    if src.count("    asc_init();") != len(names):
        raise ValueError("unrecognized initialization")
    for name in names:
        mix = "1, kDirectStore ? 0 : 2" if name in ("fp8_gemm_impl", "bf16_gemm_impl") else "1, 2"
        src = once(
            src,
            "__global__ __mix__(" + mix + ") void " + name + "(",
            "__aicore__ inline void " + name + "_stage(",
        )
    replacement = (
        '    static_assert(!kDirectStore, "This stage requires the mixed GEMM variant");'
        if names in (("fp8_gemm_impl",), ("bf16_gemm_impl",))
        else "    // Caller owns one-time initialization."
    )
    src = src.replace("    asc_init();", replacement)
    if any(key in src for key in ("__global__", "get_replicated_args<", "asc_init();", "<<<")):
        raise ValueError("residual launcher")
    return "// Local stage experiment. Modified from DeepGEMM-Ascend " + PINS["deepgemm"] + ".\n" + src


def online_mqa(src):
    """Only specialize paged FP4 decode. Preserve scheduler, SF and score credits."""
    src = once(
        src,
        "#include <deep_gemm/ascend.hpp>",
        '#include <deep_gemm/ascend.hpp>\n#include "target40/kv_core.hpp"',
    )
    src = once(src, "    typename MakeScheduler\n>", "    typename MakeScheduler, bool kOnline = false\n>")
    src = once(
        src,
        "    bool kUseAscendKVLayout\n>\n__aicore__ inline void paged_mqa_logits_impl_stage",
        "    bool kUseAscendKVLayout, bool kOnline = false\n>\n__aicore__ inline void paged_mqa_logits_impl_stage",
    )
    src = once(
        src,
        "kPageSize, kUseAscendKVLayout, decltype(make_scheduler)>",
        "kPageSize, kUseAscendKVLayout, decltype(make_scheduler), kOnline>",
    )
    src = once(
        src,
        "    const MakeScheduler& make_scheduler\n",
        "    const MakeScheduler& make_scheduler, __gm__ uint16_t* block_peaks=nullptr\n",
    )
    tail = "    __gm__ uint32_t* indices, __gm__ uint32_t* metadata\n"
    src = once(src, tail, tail.rstrip() + ", __gm__ uint16_t* block_peaks=nullptr\n")
    call = (
        "decltype(make_scheduler), kOnline>(\n        q, kv, sf_q, sf_kv, weights, logits, make_scheduler"
    )
    src = once(src, call + ");", call + ", block_peaks);")
    init = """        constexpr uint32_t tail = aligned(ub_sf_kv.offset(kNumSFUBStages), 256u);
        static_assert(!kOnline || (kIsPaged && kIsFP4 && SPLIT_KV==512 && kNumHeads==32 && kNumScoreStages==3
                      && tail + ::mega::v41::kv::online::Scratch <= kUBBudgetBytes));
        auto winners = reinterpret_cast<::mega::v41::kv::online::Local>(tail);
        auto partials = reinterpret_cast<::mega::v41::kv::online::Buffer>(logits.addr);
        uint32_t current = ~0u;
        const auto publish = [&]() __aicore__ {
            if constexpr (kOnline) {
                if (current != ~0u) {
                    asc_vf_call<::mega::v41::kv::online::flush>(
                        dim3(256,1,1), winners, partials, current, uint32_t(block_idx), sub_id);
                    asc_sync_pipe(PIPE_ALL);
                }
            }
        };
"""
    marker = "        auto scratch = ub_logits_head.ptr();"
    src = once(src, marker, init + marker)
    marker = "            auto pending_logits = ub_logits[pending_batch_idx * kNumScoreStages].ptr();"
    src = once(src, marker, "            if constexpr (kOnline) return;\n" + marker)
    marker = "            // Defer this batch's output until the next batch or exit."
    src = once(
        src,
        marker,
        """            if constexpr (kOnline) {
                // One query per request. Reversed pairs are already repaired.
                asc_sync_pipe(PIPE_ALL);
                for (uint32_t i=0; i<num_score_tiles; ++i) {
                    const auto d = tile_desc[i];
                    const bool fresh = current != d.q_idx;
                    if (fresh) publish();
                    current = d.q_idx;
                    const auto row = ub_logits[logits_batch_idx*kNumScoreStages+i].ptr();
                    asc_vf_call<::mega::v41::kv::online::feed>(dim3(256,1,1), winners,
                        reinterpret_cast<__ubuf__ const uint16_t*>(row), d.kv_idx, d.actual_kv, fresh,
                        block_peaks ? block_peaks+uint64_t(d.q_idx)*(logits.stride_outer/8) : nullptr);
                    asc_sync_pipe(PIPE_ALL);
                }
                logits_batch_idx ^= 1;
                num_score_tiles = 0;
                return;
            }
"""
        + marker,
    )
    marker = "        // Flush local logits before joining the other AIV."
    return once(src, marker, "        publish();\n" + marker)


def flash_stage(src):
    # The body already is a device function. Remove its adjacent host launch
    # and standalone entry. Keep param, aux and per-stage flag semantics intact.
    marker = "template<typename Kernel>\n__global__ __mix__(1, 2) void sparse_attn_fwd_kernel("
    if src.count(marker) != 1 or "void Kernel<CONFIG>::sparse_attn_fwd_kernel_devfunc(" not in src:
        raise ValueError("unrecognized FlashMLA implementation")
    body = flash_tiles(src.split(marker)[0])
    body = once(
        body, "    AscendC::InitSocState();", "    // Caller must cover InitSocState at outer entry."
    )
    if "__global__" in body or "<<<" in body:
        raise ValueError("unexpected FlashMLA launch")
    return (
        "// Local stage experiment from FlashMLA " + PINS["flashmla"] + ".\n" + body + "\n} // namespace\n"
    )


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def generate(bank):
    """Select the transitive device headers only, never raw Python or tests."""
    upstream.verify(bank)
    out = {}
    manifest = {"pins": PINS, "checks": "source transformation only", "entries": {}}

    def add(dest, key, edit=None):
        path = Path(dest)
        if path.is_absolute() or ".." in path.parts or dest in out:
            raise ValueError(f"bad device path {dest}")
        original = bank[key]
        text = original if edit is None else edit(original)
        if "__global__" in text or "<<<" in text:
            raise ValueError(f"standalone launch in {dest}")
        out[dest] = text
        manifest["entries"][dest] = dict(
            source=key,
            original=upstream.digest(original),
            output=upstream.digest(text),
            adapted=original != text,
        )
        return text

    todo = set(SPECS) | set(EXTRA)
    seen = set()
    while todo:
        name = min(todo)
        todo.remove(name)
        seen.add(name)

        def convert(text, name=name):
            if name in SPECS:
                return dg_stage(text, *SPECS[name])
            if name in EXTRA:
                stage = explicit_stages(text, EXTRA[name])
                return online_mqa(stage) if name == "mqa_logits.hpp" else stage
            return text

        text = add("include/deep_gemm/" + name, "deepgemm/" + DG_ROOT + name, convert)
        todo.update(set(re.findall(r'^\s*#include [<"]deep_gemm/([^>"]+)[>"]', text, re.M)) - seen)

    todo = set(POD_STAGES)
    seen = set()
    while todo:
        name = min(todo)
        todo.remove(name)
        seen.add(name)
        text = add(
            "include/deep_gemm_pod/" + name,
            "pod/" + DG_ROOT + name,
            lambda src, name=name: pod_route_guard(pod_header(src, name), name),
        )
        todo.update(set(re.findall(r'^\s*#include [<"]deep_gemm_pod/([^>"]+)[>"]', text, re.M)) - seen)

    for suffix in ("common", "quant_fp4_g16", "quant_fp8"):
        name = "kv_compress_epilog_v2_" + suffix + ".h"
        add("vllm_vf/" + name, "vllm/" + KV_ROOT + name)
    flash = [FLASH_ROOT + k + ".h" for k in ("kernel", "kernel_body", "config", "fast_div_mod")]
    flash += ["csrc/params.h", "csrc/cuda_kernels/kv_cache_format.h"]
    flash += [
        "csrc/3rdparty/kerutils/include/kerutils/" + k
        for k in ("kerutils_for_ascend_npu.h", "common/common.h", "device/ascend/common.h")
    ]
    for path in flash:
        add(
            "flash/" + path,
            "flashmla/" + path,
            flash_stage
            if path.endswith("/kernel_body.h")
            else flash_config
            if path == FLASH_ROOT + "config.h"
            else None,
        )

    def select_stage(text):
        # Keep the upstream device body, drop both dispatch layers.
        marker = "// Per-row dispatch, __global__ wrapper and host-side launch"
        if text.count(marker) != 1 or text.count("void topk_select_kernel(") != 1:
            raise ValueError("unrecognized DeepSelect launcher")
        return (
            "// Adapted from DeepSelect "
            + PINS["deepselect"]
            + "\n"
            + text.split(marker)[0]
            + "} // namespace topk_select_ascend\n"
        )

    add("include/deepselect/structs.h", "deepselect/csrc/structs.h")
    for name in ("config.h", "kernel.h", "kernel_body.h"):
        add(
            "include/deepselect/" + name,
            "deepselect/csrc/ascend_kernels/bf16/" + name,
            select_stage if name == "kernel_body.h" else None,
        )
    for name in sorted(PINS):
        add(f"licenses/{name}/LICENSE", f"{name}/LICENSE")
    manifest["pod_headers"] = {
        source.removeprefix("pod/deep_gemm/"): upstream.digest(contents)
        for source, contents in bank.items()
        if source.startswith("pod/" + DG_ROOT) or source == "pod/deep_gemm/mega/inference.py"
    }
    out["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True)
    return out


def package(bank):
    files = {**generate(bank), **PROBES, "layout_probe.cpp": HOST}
    return dict(files=files, sha=fingerprint(files))


def workspace(pkg):
    return {f"{ROOT}/{rel}": text for rel, text in pkg["files"].items()}


HOST = r"""
#include <algorithm>
#include <cstdio>
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
#include <deep_gemm/layout/mega_mhc.hpp>
#include <deep_gemm/layout/mega_gate.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include "target40/pod_layout.hpp"
#include <cassert>
using namespace deep_gemm;
int main() {
    using namespace mega::v41;
    static constexpr uintptr_t base = 0x10000000;
    deep_gemm_pod::layout::mega_mhc::NormArgs norm{0, {0}, {0}, 0, 0, {0}, {0}, {0}, {0}, 0, {0}, 0};
    deep_gemm::mega_gate::layout::KernelArgs<uint16_t> gate{};
    bind_pod_b64(norm, gate, {base, 7, nullptr}, 0x20000000);
    assert(norm.y_bf16.addr == gate.gm_a.addr && gate.shape_m == 64 && gate.gate.ep_rank == 7);
    assert(norm.y_fp4.addr == base + pod64.x_A4.offset && norm.y_fp4.stride_outer == 2560);
    assert(norm.y_fp8.addr == base + pod64.input.acts.data.offset && norm.y_fp8.stride_outer == 5120);
    assert(norm.y_fp8_sf.addr == base + pod64.input.acts.sf.offset && norm.y_fp8_sf_stride == 80);
    assert(norm.y_sf.addr == base + pod64.x_A4_sf.offset && norm.y_sf_stride == 80);
    assert(norm.y_fp8_sf.addr != norm.y_sf.addr);
    assert(reinterpret_cast<uintptr_t>(gate.gate.topk_idx) == base + pod64.input.topk_idx.offset);
    assert(reinterpret_cast<uintptr_t>(gate.gate.topk_weights) == base + pod64.input.topk_weights.offset);
    std::printf("pod64_bytes=%llu routed_strides=%u/%u sf_pairs=%u/%u\n",
        (unsigned long long)pod64.num_aligned_bytes, pod64.routed.l1_acts.data_row_stride,
        pod64.routed.l2_acts.data_row_stride, pod64.routed.l1_acts.sf_row_stride,
        pod64.routed.l2_acts.sf_row_stride);
    using namespace layout::mega_mhc;
    constexpr MegaHCWorkspaceLayout<kNumHCOutputs,kNumKSplits> hc(64);
    static_assert(hc.num_bytes == 53248);
    static_assert(kNumAICores == 32 && kNumAIVs == 64);
    static_assert(sizeof(experimental::QKVLoRAArgs)==160 && sizeof(mega_wo::WvOProjArgs)==80);
    std::printf("MHC_workspace_bytes=%llu MHC_arg_bytes=%zu\n",
                (unsigned long long)hc.num_bytes, sizeof(KernelArgs));
    for(unsigned cap: {64,128,512,2048,4096}) {
        mega_moe::layout::Workspace w{{8,384,1,cap,6,5120,2304}};
        std::printf("cap=%u bytes=%llu MiB=%llu ring_rows=%llu\n",cap,
            (unsigned long long)w.num_aligned_bytes,
            (unsigned long long)(w.num_aligned_bytes>>20),
            (unsigned long long)w.config.num_ring_rows);
    }
}
"""

# Type/instantiation test only. No host wrapper, no allocations or launches.
QKV = r"""
#include "target40/projections.hpp"
#include "target40/c2.hpp"
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
using namespace deep_gemm;
#ifndef DG_DEVICE_CODE
#error "Bisheng device build required"
#endif
__global__ __mix__(1, 2) void mega_qkv_compile_probe(experimental::QKVLoRAArgs args) {
    asc_init();
    mega::v41::qkv_b64(args);
    mega::v41::qkv_index_b64(args);
}
__global__ __mix__(1, 2) void mega_c2_compile_probe(mega::v41::C2Args args) {
    asc_init();
    mega::v41::c2_b64(args);
}
__global__ __mix__(1, 2) void mega_wo_compile_probe(mega_wo::WvOProjArgs args) {
    asc_init();
    mega_wo::v41f_wv_o_proj_kernel_stage<64, true>(args);
}
"""

FLASH = r"""
#include "ascend_kernels/prefill/sparse/kernel_body.h"
using namespace ascend::prefill::sparse_fwd;
using F = Kernel<Config{SparseAttnFwdMode::Decode,64,640,true,ModelType::V41,ModelType::V41_FP4,true,false}>;
__global__ __mix__(1,2) void mega_flash_compile_probe(F::Params p, F::AuxParams aux) {
    AscendC::InitSocState();
    F::sparse_attn_fwd_kernel_devfunc(p,aux);
}
"""


PROBES = {
    "select_probe.asc": r"""
#include "target40/deepselect.hpp"
__global__ __mix__(1,2) void select_control(__gm__ bfloat16_t* x,__gm__ uint32_t* n,
                                           __gm__ int32_t* y,unsigned stride) {
    AscendC::InitSocState();
    if ASC_IS_AIV { mega::v41::deepselect_b64(x,n,y,stride); }
}
extern "C" int mega_select_b64(bfloat16_t* x,uint32_t* n,int32_t* y,unsigned stride,aclrtStream stream) {
    if (!x || !n || !y || stride<512 || stride>524288 || stride%16) return -1;
    select_control<<<32,0,stream>>>(x,n,y,stride);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
""",
    "qkv_wo_probe.asc": QKV,
    "flash_probe.asc": FLASH,
    "score_probe.asc": r"""
#include "target40/index_score.hpp"
#include <deep_gemm/paged_sparse_mqa_logits.hpp>
#include <deep_gemm/fp8_gemm.hpp>
__global__ __mix__(1,2) void mega_score_probe(mega::v41::ScoreArgs a) {
    asc_init();
    mega::v41::index_score<false, 64, false>(a);
}
""",
    "kv_probe.asc": r"""
#include "kv_compress_epilog_v2_quant_fp4_g16.h"
#include "kv_compress_epilog_v2_quant_fp8.h"
""",
    "hc_gate_probe.asc": r"""
#include "target40/hc.hpp"
__global__ __mix__(1,2) void mega_hc_probe(mega::v41::HC a) {
    asc_init();
    mega::v41::hc_b64<false>(a);
}
__global__ __mix__(1,2) void mega_gate_probe(mega::v41::Gate a) {
    asc_init();
    mega::v41::gate_b64<true>(a);
}
""",
    "pod_a4_probe.asc": r"""
#include "target40/hc.hpp"
#include "target40/ep8_w4a8.hpp"
#include "target40/ep8_w4a4.hpp"
using namespace mega::v41;
// Compile-only entry points. Never run these as a multi-launch layer.
__global__ __mix__(1,2) void mega_dual_probe(PodHC h, Gate gate, pod::layout::SymBuffer s, uintptr_t bf) {
    asc_init();
    bind_pod_b64(h.norm_args, gate, s, bf);
    hc_expert_b64(h);
}
#include "pod_ep8.asc"
""",
    "ep8_control_probe.asc": r"""
#include "target40/ep8_w4a8.hpp"
using namespace mega::v41;
__global__ __mix__(1,2) void mega_ep_probe(__gm__ bfloat16_t* out, __gm__ int32_t* stats,
                                           moe::layout::Weights w, moe::layout::SymBuffer s) {
    asc_init();
    ep8_w4a8<64, false>(out, stats, w, 64, 10.0f, s, nullptr, 0.0f);
}
""",
}


def stage(pkg, output, host_check):
    # Reuse only a byte-identical set. Never mix headers from two revisions.
    expected = pkg["files"]
    if output.exists():
        paths = list(output.rglob("*"))
        if (
            output.is_symlink()
            or any(p.is_symlink() for p in paths)
            or {p.relative_to(output).as_posix(): p.read_bytes() for p in paths if p.is_file()}
            != {k: v.encode() for k, v in expected.items()}
        ):
            raise ValueError(f"unexpected/stale files in {output}, choose a fresh directory")
    else:
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            tree = Path(tmp) / "data"
            for rel, value in expected.items():
                dest = tree / rel
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(value.encode())
            tree.rename(output)
    if host_check:
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "layout_probe"
            sp.run(
                [
                    "g++",
                    "-std=c++20",
                    "-I",
                    str(output / "include"),
                    "-I",
                    str(upstream.HERE.parent / "csrc"),
                    str(output / "layout_probe.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            sp.run([str(exe)], check=True)


# Lexical evidence only. A reviewer must still establish reachability from the
# production loop, outputs used by successors, and numerical equivalence.
CALLS = {
    "kv": ("VFProcessMxFp4Group16RowBatchPerfVF", "VFProcessMxFp8FullRowPerfVF"),
    "score": ("paged_mqa_logits_impl_stage", "mqa_logits_core_impl", "mqa_logits_impl_stage"),
    "c2": ("bf16_gemm_impl_stage",),
    "qkv": ("v41f_qkv_lora_kernel_stage", "qkv_projection"),
    "flash": ("sparse_attn_fwd_kernel_devfunc",),
    "wo": ("v41f_wv_o_proj_kernel_stage",),
    "hc": ("mega_mhc_kernel_stage",),
    "gate": ("mega_gate_impl_stage",),
    "sparse_score": ("paged_sparse_mqa_logits_impl_stage", "paged_sparse_mqa_prefetch_kv"),
    "hc_a4": ("mega_mhc_dual_stage",),
    "ep": ("mega_moe_a4_stage",),
}
PORTS = "mega/target40/ports.json"


def audit_calls(files, gate):
    from posixpath import dirname, normpath

    overrides = json.loads(files.get(PORTS, "{}"))
    if not isinstance(overrides, dict) or not set(overrides) <= set(CALLS):
        raise ValueError(f"{PORTS}: key must be an operator ID")
    # Traverse only Mega headers included by target40.asc, never the generated
    # definitions themselves, tests or plain declarations in other files.
    todo = ["csrc/target40.asc"]
    code = {}
    while todo:
        path = todo.pop()
        if path in code:
            continue
        text = files.get(path, "")
        clean = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
        for inc in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)[">]', clean, re.M):
            for folder in (dirname(path), "csrc"):
                rel = normpath(folder + "/" + inc)
                if rel.startswith("csrc/") and rel in files:
                    todo.append(rel)
                    break
        code[path] = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
    receipt = {}
    for key in gate.get("reuse", []):
        if key not in CALLS:
            raise ValueError(f"unknown operator ID {key}")
        sites = []
        for path, text in sorted(code.items()):
            for symbol in CALLS[key]:
                match = re.search(r"\b" + symbol + r"\s*(?:<[^;{}]*?>\s*)?\(", text)
                if match:
                    sites.append(
                        dict(path=path, symbol=symbol, line=text.count("\n", 0, match.start()) + 1)
                    )
        # Both adaptations share one header. Including it to get the HC
        # producer alone must not qualify as dispatch/combine coverage.
        if key in ("ep", "hc_a4") and sites:
            wrapper = "ep8_w4a4" if key == "ep" else "hc_expert_b64"
            adapter = "csrc/target40/ep8_w4a4.hpp"
            if all(site["path"] == adapter for site in sites) and not any(
                re.search(r"\b" + wrapper + r"\s*(?:<[^;{}]*?>\s*)?\(", text)
                for path, text in code.items()
                if path != adapter
            ):
                sites.clear()
        port = overrides.get(key)
        if port is not None:
            required = ("reason", "source", "file", "symbol", "differential")
            if (
                not isinstance(port, dict)
                or not all(isinstance(port.get(k), str) and port[k].strip() for k in required)
                or port["file"] not in code
                or not port["symbol"].isidentifier()
                or not re.search(r"\b" + port["symbol"] + r"\b", code[port["file"]])
            ):
                raise ValueError(f"{PORTS}: incomplete port evidence for {key}")
        if not sites and not port:
            raise ValueError(
                f"{key}: call {CALLS[key]} from target40 or document a verified port in {PORTS}"
            )
        receipt[key] = dict(sites=sites, port=port)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=upstream.DEFAULT)
    parser.add_argument("--out", type=Path, default=upstream.HERE.parent / ROOT)
    parser.add_argument("--host-check", action="store_true")
    parser.add_argument("--build", action="store_true", help="compile the target40 library with Bisheng")
    parser.add_argument("--build-pod", action="store_true", help="compile the standalone EP8 diagnostic")
    parser.add_argument(
        "--build-backbone", action="store_true", help="compile V4.1-Flash 40-layer EP8 entry"
    )
    parser.add_argument("--build-chain", action="store_true", help="compile optional two-layer EP8 entry")
    parser.add_argument("--build-select", action="store_true", help="compile pinned DeepSelect control")
    args = parser.parse_args()
    pkg = package(upstream.read_bundle(args.upstream))
    stage(pkg, args.out, args.host_check)
    if args.build_backbone or args.build or args.build_pod or args.build_chain or args.build_select:
        if __package__:
            from . import remote
        else:
            import remote
        root = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
        if not root or args.out.resolve() != upstream.HERE.parent / ROOT:
            parser.error("--build needs CANN and the default output path")
        for enabled, name in (
            (args.build_backbone, "backbone40"),
            (args.build, "target40"),
            (args.build_pod, "pod_ep8"),
            (args.build_chain, "chain_ep8"),
            (args.build_select, "select_probe"),
        ):
            if enabled:
                tmp = f"build/{name}.tmp.so"
                source = f"build/reuse/{name}.asc" if name == "select_probe" else f"csrc/{name}.asc"
                command = remote.build_args(Path(root), source, tmp, reuse=True)
                if name == "backbone40":
                    for var, default, values in (
                        ("MEGA_V12_WO", "2", ("0", "1", "2")),
                        ("MEGA_V12_QA", "1", ("0", "1", "2")),
                        ("MEGA_V12_LEAD", "4", ("0", "2", "4")),
                        ("MEGA_V11_HC", "1", ("0", "1", "2")),
                        ("MEGA_V11_QKV", "1", ("0", "1", "2")),
                        ("MEGA_V11_WV", "1", ("0", "1", "2")),
                        ("MEGA_V10_Q", "1", ("0", "1", "2")),
                        ("MEGA_V10_W", "64", ("0", "32", "64")),
                        ("MEGA_V10_HC", "1", ("0", "1", "2")),
                    ):
                        option = os.getenv(var, default)
                        if option not in values:
                            parser.error(f"invalid {var}={option}")
                        command.insert(1, f"-D{var}={option}")
                        print(var, option, flush=True)
                    for var, default in (
                        ("MEGA_V9_SYNC", "3"),
                        ("MEGA_V9_PEAKS", "1"),
                        ("MEGA_V9_AHEAD", "1"),
                    ):
                        option = os.getenv(var, default)
                        if option not in (("0", "1", "2", "3") if var == "MEGA_V9_SYNC" else ("0", "1")):
                            parser.error(f"invalid {var}={option}")
                        command.insert(1, f"-D{var}={option}")
                        print(var, option, flush=True)
                    for var, default, control, define in (
                        ("MEGA_GATE_N", "64", "128", "MEGA_GATE_N128"),
                        ("MEGA_GAIN_TEAMS", "4", "1", "MEGA_GAIN_SINGLE"),
                    ):
                        option = os.getenv(var, default)
                        if option not in (default, control):
                            parser.error(f"{var} must be {default} or {control}")
                        if option == control:
                            command.insert(1, "-D" + define)
                        print(var, option, flush=True)
                sp.run(command, cwd=upstream.HERE.parent, check=True)
                os.replace(upstream.HERE.parent / tmp, upstream.HERE.parent / f"build/{name}.so")
    print("Device tree", args.out, pkg["sha"], "No device execution.")


if __name__ == "__main__":
    main()
