# Round 21 — 打包路径首测与向量化 scale 展开

## 首次吞吐测量（64 tokens × 64 heads × topk 512，pingpong，单次 Event p50）

| 路径 | p50 µs | p10 | p90 |
|---|---:|---:|---:|
| BF16 staging（Round 10） | 78.79 | 76.67 | 82.04 |
| 打包 MXFP（标量 scale 展开） | 726.85 | 725.51 | 728.79 |
| 打包 MXFP（向量化展开） | **224.75** | 223.73 | 225.69 |

首次打包路径比 BF16 慢约 9.2×；profile（`/mnt/shared/c00507245/mega/profile_r21_packed`）显示
`aiv_scalar_time` 277.6 µs、AIC fixpipe 689.5 µs（等待 AIV1 供数），瓶颈是逐行标量展开
16/32 个 BF16 scale。将标量展开整体移入 `__simd_vf__` 后内核 704→202 µs（profile），
`aiv_scalar_time` 277.6→14.5 µs，p50 726.85→224.75 µs（3.23×），仍为 BF16 的 2.85×。

## 实现（`csrc/paged.hpp`）

- `expand_fp8_scales_vf(packed, scales)`：对每行 16 个 BF16 group-32 scale 用
  `asc_loadalign_brc_elem` + `asc_bfloat162float(EVEN)` 广播，再按 `idx<16/32/48`
  三段 `asc_select` 生成 4×64-lane 展开向量写回 Scales。
- `expand_fp4_scales_vf(packed, scales)`：整行 32 个 BF16 scale 一次 `asc_loadalign`
  → EVEN/ODD 转 FP32 → 两级 `asc_intlv` 得到 `[s0,s0,s1,s1,…]` 的 64-lane 向量。
- 数据流由 `MTE2→S→V` 改为 `MTE2→V`，移除全部标量 scale 循环与 `PIPE_S` 同步，
  decode 函数与 UB 布局不变。

## 验证

- 950DT：5 计划 × 4 宽度组合 × tail 有效/无效共 40 次启动全部通过；计划间 bit-equal，
  maxdiff 0.00191–0.00250，NaN=0。
- `build.sh npu` 通过；`build.sh host` + `pytest -q` **46 passed**。
- BF16 主路径/ABI/五计划未改。
