# Round 13 — AIV 原生 MXFP4/MXFP8 解包在真实 NPU 上逐位一致

上一轮落地了 `mega/quant.py` 的 host 参考；本轮把同一解码语义实现到
Ascend AIV 设备侧，形成可独立编译、独立启动的**正确性探针**
`tools/quant_probe.asc`（标量原型，尚未接入性能主 kernel），并验证真实
NPU 硬件上的字节序、分组 scale 与 BF16 RNE 舍入完全一致。

## 探针实现

- 单 AIV kernel `probe::decode_kernel<<<1>>>`：
  - `asc_copy_gm2ub_align_sync` 把原始打包行搬入 UB；
  - 标量逐行解码：宽度 320 按低 nibble 先、高 nibble 后展开 E2M1，
    每 16 元素后取下一个 BF16 scale；宽度 544 按 E4M3FN 逐字节解码，
    每 32 元素后取下一个 BF16 scale；
  - FP32 相乘后按 round-to-nearest-even 写回 BF16 位模式到 UB；
  - `asc_copy_ub2gm_align_sync` 输出 `[rows, 512]` BF16 原始位。
- 主机脚本 `tools/quant_probe.py`：用 `mega.quant.quantize_rows` 生成
  32 行随机 BF16 的 320/544 载荷，上传 NPU 调用探针，与
  `mega.quant.unpack_rows` 比较位模式。

## 验证结果（节点 20，950DT）

| 格式 | 行数 | 输出 vs `unpack_rows` | maxdiff |
|---|---:|---|---:|
| MXFP4 E2M1 G16（宽度 320） | 32 | bit_equal = True | 0.0 |
| MXFP8 E4M3FN G32（宽度 544） | 32 | bit_equal = True | 0.0 |

设备语义确认：
- E4M3FN 只有 `exp=15,mant=7`（0x7F/0xFF）为 NaN，`exp=15` 的其余编码是
  有限值（最高 448）；首版按 IEEE 思路把整个 `exp=15` 判成 NaN，导致
  2.25 等值变成 0x7FFF，已按 FN 语义修正。
- 打包行在 UB 中的小端 scale 字节序与 host `view(torch.bfloat16)` 一致，
  无需额外交换。

## 代码与流程状态

- 新增 `tools/quant_probe.asc`、`tools/quant_probe.py`；不改变
  `csrc/dual_bank.asc` / `csrc/paged.hpp` / 五计划 / ABI，Round 10 的
  性能与 NPU 产物保持不变（仍为 58.52 µs 最优）。
- 编译方式（容器内）：
  `bisheng -std=c++17 -O2 -shared -fPIC --npu-arch=dav-3510 <includes> tools/quant_probe.asc -L$ASCEND_HOME_PATH/lib64 -lascendcl -o build/quant_probe.so`
- 下一步：把标量探针改成向量寄存器路径（`asc_e4m32float` 四分之一寄存器 +
  `asc_e2m1x22bfloat16` 四分之一寄存器 + 向量 scale 乘）并嵌入 AIV1 staging，
  目标是在 320/544 宽度下让 `MTE2` 读取量降到 BF16 的 5/8 与 17/32，
  再通过 `mega_paged` 缓存宽度参数走通完整单 kernel 路径。
