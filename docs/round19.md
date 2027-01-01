# Round 19 — 打包缓存完整 AIV1 staging 序列探针逐位一致

在 `tools/quant_probe.asc` 新增 `probe::stage_probe_kernel` /
`quant_stage_probe_launch`：把生产 AIV1 单 tile staging 的完整数据流
一次性放进单 AIV 验证——页表 ids 读取、按 `j` 分派压缩/SWA bank、
无效 slot 清零、每行 `gm2ub` 打包行 gather、SIMD 向量解码（MXFP4/MXFP8）、
`asc_copy_ub2ub` 生成生产 NZ 面板布局并搬出。UB 使用与生产一致的整块布局：

| 区域 | 大小 |
|---|---|
| packed rows（64×544 上限） | 34,816 B |
| scales 展开（64×256 float 上限） | 65,536 B |
| row-major BF16 输出（64×512×2） | 65,536 B |
| NZ 面板（64×512×2） | 65,536 B |
| ids（64×int32） | 4,096 B→16,384 B 预留 |
| **合计** | **247,808 B < 253,952 B** |

## 950DT 验证（`tools/quant_probe.py`）

slots 含随机有效/负数/越界值，压缩 bank pages16、SWA bank pages8；
分别测 tile 前 64 行（j=0..63，压缩 bank）与 SWA 64 行（j=128..191，
base=128），预期为 `materialize_packed(cmp,win,slots)` 对应行重排 NZ：

| 路径 | 结果 |
|---|---|
| stage probe width 320, base 0 / 128 | **bit_equal=True, maxdiff=0.0** |
| stage probe width 544, base 0 / 128 | **bit_equal=True, maxdiff=0.0** |
| 既有标量/向量/gather/NZ 各探针 | 全部 bit_equal=True（回归） |

该结果覆盖了原生打包缓存进入生产 staging 所需的全部数据变换与 UB 容量
约束；下一轮可将此 `stage_probe` 流程按生产 tile/Rows 流水（half0/half1、
L1 环槽、与 AIC 的 FILLED/RELEASED 事件）迁入 `paged.hpp`，并增加
`mega_paged` 的打包宽度参数与页表映射（保持 ABI/五计划兼容）。
