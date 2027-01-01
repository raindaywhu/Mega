# Round 17 — 寄存器向量解包探针补全：MXFP4 & MXFP8 全部逐位一致

本轮在 `tools/quant_probe.asc` 新增 MXFP4（width 320）SIMD VF 向量解包
`probe::decode_fp4_vec_kernel` / `quant_decode_fp4_vec_launch`，与 Round 16 的
MXFP8 探针一起完成两种打包宽度的向量解码闭环；真实 950DT 上两条向量路径
与 `mega/quant.py` `unpack_rows` **bit_equal=True, maxdiff=0.0**。

## MXFP4 向量映射（width 320）

- 布局：256 B E2M1 nibbles（低 nibble=偶特征）+ 32 个 BF16 group-16 scale。
- 先用 `probe::fp4_map_kernel` 实测 `asc_e2m1x22bfloat16` 的 quarter 语义：
  quarter k 按 byte 步长4读取（字节 `4m+k`），每字节展开为低/高 nibble 两个
  BF16 输出（qk 的 lane `2m`/`2m+1` 对应特征 `8m+2k`/`8m+2k+1`），
  `mask` 同样必须是 b8 全 256 bit。
- 每 quarter 的 128-lane BF16 用 `asc_bfloat162float(..., ASC_POSITION_EVEN/ODD)`
  提取成 8 个 64-lane FP32 向量（qk 偶/奇 nibble），乘同一 scale 向量
  `s[m]=scale[m/2]`（32 个 group-16 scale 各展开 2 个 m 槽）。
- 四级 `asc_intlv` 树：`intlv(e0,e2)`/`intlv(e1,e3)` → `intlv` 得 4 个
  128 特征块的偶特征向量 X0..X3；奇特征同理 Y0..Y3。
- `asc_float2bfloat16_rn(X, EVEN)` + `asc_float2bfloat16_rn(Y, ODD)` +
  奇偶 mask `asc_select` 合成连续 128-lane BF16，写回 4 块 = 512 特征。

## 验证

同一次 `python tools/quant_probe.py quant_probe.so`（950DT）输出：

| 路径 | 结果 |
|---|---|
| 标量 width 320 / 544 | bit_equal=True, maxdiff=0.0 |
| **向量 width 320（MXFP4）** | **bit_equal=True, maxdiff=0.0** |
| **向量 width 544（MXFP8）** | **bit_equal=True, maxdiff=0.0** |
| gather 双 bank width 320 / 544 | bit_equal=True, maxdiff=0.0 |

## 下一步

- 将向量解包与 UB→L1 NZ（`ub2l1`）面板布局合并，接入 AIV1 staging；
- 为 `mega_paged` / Python 入口加缓存宽度（320/544）参数并保持 ABI/五计划顺序；
- 真实 replay 数据下验证打包缓存原生路径与 BF16 路径数值一致。
