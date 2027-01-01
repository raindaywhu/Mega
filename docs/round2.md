# Round 2 — gather pipeline (MTE2/MTE3 overlap)

Environment unchanged from round 1: CANN `9.3.0.P253`, `SOC_VERSION=ascend950dt_9582`,
torch `2.13.0+cpu`, torch_npu `2.13.0.post1+dev20261216`, Ascend950DT (32 cube / 64 vector),
`nproc=1`, 8 cards.

Goal metric: Batch 64, Head 64, TopK 512, `h16_pingpong` p50
(**round 1: 301.04 µs**).

## Two experiments

### A. Rejected: burst-mode GM→UB straight into NZ UB layout + one ub2l1 per stripe

Idea: land each 512-wide BF16 row as 32 panels of 32 B (panel stride 512 B) using the
3510 `asc_copy_gm2ub_align(..., burst_count=32, burst_len=32, src_stride=32, dst_stride=512)`
form, so a 16-row stripe reaches L1 with one `asc_copy_ub2l1(32, 16, 0, N-16)` call.
This cut AIV scalar 131 → 46 µs and MTE3 75 → 43 µs, but MTE2 exploded:

| h16_pingpong (Batch64/Head64/TopK512) | round 1 | burst-NZ variant |
| --- | ---: | ---: |
| kernel duration (µs) | 298.06 | 575.30 |
| aiv_mte2_time (µs) | 63.47 | 242.04 |
| aiv_mte3_time (µs) | 75.40 | 43.40 |
| aiv_scalar_time (µs) | 131.02 | 46.09 |

Normal-mode MTE2 with 32 B bursts and a 512 B destination stride reaches only ~26 GB/s
per AIV vs ~100 GB/s for contiguous row reads (≈24576 bursts per team). Dropped.

### B. Kept: double-buffered stripe staging (row-major UB, coalesced reads)

`stage_pages` now alternates two 16-row UB staging buffers per stripe with pipe events
(ready: `MTE2→MTE3` EVENT_ID0/1, free: `MTE3→MTE2` EVENT_ID2/3, drained at team end), so
MTE2 fills stripe s+1 while MTE3 writes stripe s to L1. Coalescing of consecutive physical
rows and the single UB zero row for masked rows are kept — both were essential: dropping
them (per-row 1 KiB reads) raised MTE2 63 → 226 µs and lost 9–10% end-to-end even with
mte3/scalar lower. Host model extended with EVENT_ID2/3 and an 8-slot local event array.

Verification (all clean): `build/host.so` 146,280 B, `build/mega.so` 862,976 B, no warnings;
`pytest -q` 44 passed; smoke `results/20270101T004451Z-28160/` PASS; matrix `--replays 5`
`results/20270101T004505Z-28318/` PASS (68 checks, bit-equal preserved); throughput
`results/20270101T004538Z-28892/` PASS 14/14.

## Throughput p50 (µs, best plan per case)

| case (tokens, heads, topk) | round 1 | round 2 | Δ |
| --- | ---: | ---: | ---: |
| 16, 8, 512 | 40.68 | 38.87 | −4.45% |
| 16, 16, 512 | 40.99 | 39.45 | −3.74% |
| 16, 64, 512 | 78.92 | 76.00 | −3.70% |
| 32, 8, 512 | 41.68 | 39.99 | −4.05% |
| 32, 16, 512 | 42.04 | 40.57 | −3.50% |
| 32, 64, 512 | 152.50 | 146.82 | −3.72% |
| 64, 8, 512 | 78.15 | 75.04 | −3.99% |
| 64, 16, 512 | 78.91 | 76.16 | −3.48% |
| 64, 16, 2048 | 296.41 | 283.43 | −4.38% |
| **64, 64, 512** | **301.04** | **289.55** | **−3.82%** |
| 64, 64, 2048 | 1160.27 | 1112.78 | −4.09% |
| 128, 8, 512 | 166.71 | 159.06 | −4.58% |
| 128, 16, 512 | 176.04 | 166.93 | −5.18% |
| 128, 64, 512 | 706.07 | 671.45 | −4.90% |

Pingpong is best in all 512-width cases; at 2048 width `h16_lookahead` edges out
`h16_pingpong` by <0.1% (283.43 vs 283.75; 1112.78 vs 1113.87).

## Profiling (synthetic 64/64/512, n=30 kernels, PipeUtilization)

| | h16 r1 | h16 r2 | h8 r1 | h8 r2 |
| --- | ---: | ---: | ---: | ---: |
| duration mean (µs) | 298.06 | 288.95 | 586.62 | 567.43 |
| aic_mac_time | 31.74 | 32.98 | 62.17 | 64.79 |
| aic_mte1_time | 40.32 | 42.77 | 79.09 | 85.35 |
| aic_fixpipe_time | 290.20 | 281.10 | 577.38 | 558.21 |
| aiv_vec_time | 12.73 | 12.73 | 15.38 | 15.38 |
| aiv_scalar_time | 131.02 | 132.31 | 259.95 | 262.11 |
| aiv_mte2_time | 63.47 | 88.43 | 129.71 | 177.14 |
| aiv_mte3_time | 75.40 | 74.48 | 141.02 | 144.09 |

Pipe ratios h16 r2: scalar 0.465, mte2 0.311, mte3 0.262, vec 0.045, mac 0.114, mte1 0.148,
fixpipe 0.974 (cube utilization 98.9%). MTE2 pipe time rises because it now runs
concurrently with MTE3 on the same UB (contention/overlap accounting), while total duration
falls. AIV scalar (issue + waits in `stage_pages`) is again the largest AIV pipe at ~46%.

## Next candidates

- Move KV gather off AIV1 to AIC MTE2 (`asc_copy_gm2l1_nd2nz`): AIC mte2 is idle (~0.6%),
  AIC scalar ~1.3%, while AIV1 scalar is the top AIV pipe.
- Widen `group_heads` (Rows 16 → 32) to halve teams/waves if UB/L0/L1 layouts can be
  re-packed within 216 KiB UB.
