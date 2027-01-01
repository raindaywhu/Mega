# Round 14 — 打包页表 gather + 双 bank 解码在 NPU 上逐位闭环

在 Round 13 单行解码探针基础上，本轮把**页表 slot gather、双 bank（压缩/SWA）
边界判定、无效 slot 置零、输出 tile 布局**加入同一 AIV 探针，形成与
`mega.quant.materialize_packed` 逐位一致的 NPU 参考闭环（仍为标量正确性探针，
不接入性能主 kernel，不改变 ABI/五计划）。

## 新增能力

`tools/quant_probe.asc` 新增 `probe::gather_kernel` 与 C 接口
`quant_gather_launch(cmp, win, slots, out, tokens, count, cmp_rows, win_rows, width, stream)`：

- `slots` 形状 `[tokens, count]`，先搬入 UB 后标量读取；
- 第 `j` 行按 `128 <= j < 256` 选择 SWA bank，其余选压缩 bank；
- 按 bank 行数做越界/负数判定，无效行输出 512 个 BF16 0；
- 有效行逐行 `gm2ub` 后按 320/544 宽度解码到 UB，再按 64 行块 `ub2gm` 写出
  `[tokens, count, 512]` BF16 位模式。

`tools/quant_probe.py` 增加：随机 256 槽 slot 向量（含负值与越界值）、
压缩 16 行页池 + SWA 8 行页池、宽度 320/544 各跑一次，与
`materialize_packed` 比较。

## 验证（节点 20，950DT）

| 项目 | 结果 |
|---|---|
| 单行解码 320 / 544 | bit_equal = True，maxdiff 0.0 |
| gather+双 bank+无效置零 320 | bit_equal = True，maxdiff 0.0 |
| gather+双 bank+无效置零 544 | bit_equal = True，maxdiff 0.0 |

## 向量化路径调研（下一步实现）

CANN 9.3.0 头文件确认 950DT 具备寄存器级转换：
- `asc_e4m32float(vector_fp8_e4m3fn_t, vector_bool, ASC_DISPERSE_{FIRST..FOURTH}_QUARTER)`
  （`reg_convert.h`，四分之一寄存器取数，输出 `vector_float`）；
- `asc_e2m1x22bfloat16(vector_fp4x2_e2m1_t, vector_bool, ASC_DISPERSE_*_QUARTER)`；
- `asc_mul(vector_float, ...)`、`asc_float2bfloat16_rn(vector_float, mask, EVEN/ODD)`；
- 掩码由 `asc_update_mask_b8/b16/b32` 生成。
下一步把 `gather_kernel` 内的标量循环替换为上述向量路径（先单行 320/544
向量解码与标量参考位比对，再接 UB→L1 NZ 与 AIV1 staging）。
