# Round 18 — 向量解包直出 staging NZ 布局验证

在 `tools/quant_probe.asc` 新增 `probe::decode_fp4_nz_kernel` /
`probe::decode_fp8_nz_kernel` 以及 `quant_decode_nz_launch`：单 AIV 上先按
Round 16/17 的向量路径解码打包行到 UB row-major，再用与生产
`stage_pages` 完全相同的 `asc_copy_ub2ub(nz + b*rows*32, row + b*32, rows, 1, D/16-1, 0)`
（b=0..31）整理为 L1 staging NZ 面板布局并搬出 GM 比对。

## 验证（950DT，单次 `tools/quant_probe.py` 运行）

预期布局按 host `ref.view(rows,32,16).permute(1,0,2)`：

| 路径 | 结果 |
|---|---|
| 标量 width 320 / 544 | bit_equal=True |
| 向量 NZ width 320（MXFP4） | **bit_equal=True, maxdiff=0.0** |
| 向量 NZ width 544（MXFP8） | **bit_equal=True, maxdiff=0.0** |
| 向量 row-major width 320 / 544 | bit_equal=True |
| gather 双 bank width 320 / 544 | bit_equal=True |

UB 预算：`src`（≤64×544 B）+ `scales`（≤64×256×4 B）+ `dst` row-major（64×1024 B）
+ `nz` 面板（64×1024 B）共约 237 KB < 253,952 B，满足生产 AIV UB 上限。

## 结论 / 下一步

证明“打包行 GM gather → SIMD 向量解码 → UB NZ 面板”整条 AIV1 staging
数据布局与生产 `stage_pages` 生成的 L1 KV 布局逐位一致；可将此序列作为
原生打包缓存路径迁入 `paged.hpp::stage_pages` 并增加缓存宽度参数。
后续需在 `mega_paged`/Python 入口增加打包宽度（320/544）与对应页表
映射（保持五计划/ABI 兼容），然后跑完整 NPU smoke/matrix/benchmark 流程。
