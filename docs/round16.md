# Round 16 — 寄存器向量解包探针：MXFP8 逐位一致

本轮在 `tools/quant_probe.asc` 新增单 AIV SIMD VF 解包探针
`probe::decode_vec_kernel` / C 入口 `quant_decode_vec_launch`，首次在
950DT 上跑通 MXFP8（width 544）的寄存器向量路径，与 `mega/quant.py`
`unpack_rows` **逐位一致（bit_equal=True, maxdiff=0.0）**；标量路径
（width 320/544）和 gather 双 bank 路径回归均保持逐位一致。

## 向量解包映射（width 544）

每行 512 B E4M3FN + 16 BF16 group-32 scale，按 256 B（两条向量 load）处理：

1. `asc_loadalign` 读 256 字节 fp8；`asc_e4m32float(..., ASC_DISPERSE_*_QUARTER)`
   四路取数（索引 0,4,8…；1,5,9…；2,6,10…；3,7,11…）得到 q0..q3。
2. `asc_intlv(a0,a1,q0,q2)`、`asc_intlv(b0,b1,q1,q3)`：a0 为偶数特征
   0,2,…126、a1 为 128,130,…254；b0/b1 为奇数特征。合起来覆盖 256 特征。
3. scale 按 `g=lane/16` 展开为每块 64-lane float 向量（每行 4 块），
   `asc_mul` 以 FP32 精确相乘。
4. `asc_float2bfloat16_rn(a,m32,ASC_POSITION_EVEN/ODD)` 得偶数位 a、奇数位 b
   两个 bf16 向量，再用 `asc_select(y_a,y_b,even_mask)` 合成连续
   128-lane bf16（0..127、128..255 两段），`asc_storealign` 写回 UB。

## 设备端验证得到的关键 ISA 规则

- 寄存器向量指令必须在 `__simd_vf__` 函数内使用（`__aicore__` kernel 直接调用会触发
  backend `Do not know how to split result`）；VF 内被调函数需内联可见。
- `asc_float2bfloat16_rn_merge` 在 dav-3510 只有声明无 3510 实现（仅 9201 实现），
  编译报缺定义；用 EVEN/ODD 两次转换 + `asc_select` 奇偶 mask 替代。
- `asc_eq`/`asc_arange`/`asc_and` 可构造 b16 奇偶 mask；`asc_e4m32float` 的 mask 必须
  是 **b8 全 256 bit**（`asc_update_mask_b8(256)`）。误用 b32(64) mask 会使四路中仅
  quarter0 生效（结果仅 feature%4==0 有值）。
- scalar 写 UB → VF 向量读需 `asc_sync_notify/wait(PIPE_S,PIPE_V,EVENT_ID0)`；
  VF 写 UB → MTE3 搬出需 `PIPE_V→PIPE_MTE3` 事件；`mem_bar(ST_VLD)` 在 dav-3510 不支持。

## 验证记录

- 同一次 `quant_probe.py` 运行：
  - scalar width 320/544：bit_equal=True, maxdiff=0.0（回归）
  - **vector width 544：bit_equal=True, maxdiff=0.0**
  - gather width 320/544：bit_equal=True, maxdiff=0.0（回归）

## 下一步

- 按相同方法实现 MXFP4（width 320）向量解包：`asc_e2m1x22bfloat16` 四路读取后
  转 float、scale group-16 展开乘、RNE 写回。
- 将向量解包与 UB→L1 NZ 面板写合并，接入 AIV1 staging，作为打包缓存原生路径的
  第一步；继续完成 `mega_paged` 缓存宽度参数与真实 replay 验证。
