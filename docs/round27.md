# Round 27 — 打包 decode 改用 BF16 域 scale gather，压缩向量与修复等待

Round 26（commit `a03acec`）后，打包 MXFP profile 中 `aiv_vec_time`
27.88 µs、`aiv_mte3_time` 12.60 µs、`aic_fixpipe_time` 52.90 µs，
kernel median 70.52 µs。FP8 decode 仍先把 16 个 BF16 scale 转 FP32
再交错，随后逐 chunk 做 4 次 FP32 乘再转 BF16；FP4 decode 用两次
`asc_intlv` 复制 scale。本轮改为 BF16 域 scale 复制与乘法：

- **FP8 decode**：直接从 `sv`（16 个 BF16 scale）用寄存器 BF16 gather
  取 128 lane 的 scale 向量（每 16 lane 一个 scale），索引由
  `int16 arange >> 4` 与 `+8` 位转换为 `vector_uint16_t`；`q0..q3`
  先 `asc_float2bfloat16_rn` 转 BF16，再由 `asc_select` 合并成两个
  128-lane BF16 向量，最后每 chunk 仅 **2 次 BF16 `asc_mul`**（原 4
  次 FP32 乘），并删除每行 2 次 `asc_bfloat162float` + 1 次 `asc_intlv`
  的 scale 预处理；
- **FP4 decode**：用一次寄存器 BF16 gather（索引 `arange >> 2`）替代
  两次 `asc_intlv` 的 scale 复制（`s2`/`s4`）；
- 精度等价性：FP8 E4M3FN 数值与 BF16 scale 均可被 BF16 精确表示，
  BF16 乘法与「FP32 精确乘积再 RNE 转 BF16」同为一次 RNE，实测
  打包 bit-equal 校验与 Round 26 逐项一致（maxdiff 0.00191–0.00250）；
- Q 上料、半区 0 NZ 转置 + 单次 MTE3 突发、半区 1 面板写、输出
  反置换、BF16 主路径、五计划顺序与数值契约均未改。

## 验证

- `build.sh npu` + `build.sh host` 通过。
- Host：`pytest -q` **46 passed**（14.27 s）。
- NPU smoke：`verify.sh npu --device 0 --paged-only` PASS
  （`results/20270101T191459Z-280599/report.json`）。
- NPU matrix：`verify.sh npu --device 0 --paged-only --suite matrix
  --replays 5` PASS（`results/20270101T191522Z-280764/report.json`），
  含 bit-equal 检查。
- 打包路径：5 计划 × 4 宽度组合 × tail 有效/无效共 40 次启动，分别在
  `group_heads=64`（Dual）、`group_heads=32` 与 `group_heads=8`
  （非 Dual）各跑一轮，**共 120 次全部通过**；计划间 bit-equal，
  maxdiff 0.00191–0.00250，NaN=0（与 Round 26 逐项一致）。

## 950DT profiling（64 tokens × 64 heads × topk 512，packed，pingpong，node20 card0）

同一脚本（`profile_r27_decbf.py`，30 个 kernel 样本）：

| 指标（kernel） | Round 26 | Round 27 | 变化 |
|---|---:|---:|---:|
| duration mean | 70.66 µs | **67.97 µs** | −3.8% |
| duration median | 70.52 µs | **67.87 µs** | −3.8% |
| `aiv_vec_time` mean | 27.88 µs | **26.22 µs** | −5.9% |
| `aiv_mte3_time` mean | 12.60 µs | 12.66 µs | +0.5% |
| `aic_fixpipe_time` mean | 52.90 µs | **50.17 µs** | −5.2% |
| `aiv_scalar_time` mean | 13.54 µs | 13.52 µs | −0.1% |
| `aiv_mte2_time` mean | 10.80 µs | 10.80 µs | 0% |

向量侧减少约 1.66 µs，MTE3 不变；KV 解码行更快就绪使 fixpipe 等待再
减少约 2.7 µs，净 kernel 缩短约 2.6 µs。

`packed_bench.py` 两次 Event p50：packed 91.00 / **90.45 µs**
（Round 26 为 90.37 µs），BF16 staging 78.65 / 77.54 µs，均在
同机噪声内；kernel profile 的收益主要体现在设备执行时间。

## throughput 14 组 p50（BF16 主路径，final 构建）

`verify.sh npu --device 0 --paged-only --suite throughput --warmup 10
--samples 20 --burst 10 --replays 2` PASS
（`results/20270101T191549Z-281237/report.json`）。本轮仅 `Packed` 模板
实例化改变，BF16 主路径与 Round 26 同机基线差异在 ±0.6% 内（噪声）：

| T | H | TopK | 最低 p50 方案 | p50 (µs) | h16_pingpong (µs) |
|---:|---:|---:|---|---:|---:|
| 16 | 8 | 512 | h8_pingpong | 27.978 | — |
| 32 | 8 | 512 | h8_pingpong | 28.921 | — |
| 64 | 8 | 512 | h8_pingpong | 47.686 | — |
| 128 | 8 | 512 | h8_pingpong | 93.352 | — |
| 16 | 16 | 512 | h16_pingpong | 28.608 | 28.608 |
| 32 | 16 | 512 | h16_pingpong | 29.533 | 29.533 |
| 64 | 16 | 512 | h16_pingpong | 48.790 | 48.790 |
| 128 | 16 | 512 | h16_pingpong | 94.752 | 94.752 |
| 16 | 64 | 512 | h64_pingpong | 31.359 | 95.096 |
| 32 | 64 | 512 | h64_pingpong | 32.402 | 131.361 |
| 64 | 64 | 512 | h64_pingpong | 58.264 | **207.797** |
| 128 | 64 | 512 | h64_pingpong | 113.688 | 411.390 |
| 64 | 16 | 2048 | h16_pingpong | 162.298 | 162.298 |
| 64 | 64 | 2048 | h64_pingpong | 169.920 | 793.752 |

## 已评估/调研未采用

- FP8 直接转 BF16：`reg_convert.h` 仅有 `asc_e4m32float`（四分之一
  分散）与 `asc_bfloat162e4m3_*`（反方向），无 `e4m3→bfloat16/half`
  原生转换，仍保留 4 次 FP32 转换 + 4 次 `float2bfloat16_rn`；
- 输出反置换网络：当前每组 4 输入向量用 2 `asc_deintlv` + 3
  `asc_intlv`（共 5 条），现有寄存器置换指令下未找到更短等价网络，
  保留 `unpermute_state_vf`；
- 原生量化 MMAD（`asc_mmad_mx`）：要求 A/B 两侧均为 MXFP8/FP4 量化
  输入，Q 与概率需量化，会改变严格数值契约；本轮未纳入，后续需先
  建立量化参考与误差界限再评估；
- 半区 1 仍走 32 次 strided 面板写：当前 `aiv_mte3_time` 12.66 µs
  已与 BF16 路径持平，向量侧仍先于 MTE3 成为 staging 关键路径，
  暂不增加半区 1 UB→UB 转置。

## 结论

- BF16 域 scale gather 与乘法为有效改动：profile kernel median
  70.52 → **67.87 µs**，`aiv_vec_time` 27.88 → **26.22 µs**，
  `aic_fixpipe_time` 52.90 → **50.17 µs**；120 次打包 bit-equal 与
  Round 26 逐项一致，host 46 项、NPU smoke/matrix 与 14 组吞吐通过，
  保留。
- 下一步（Round 28）继续压缩 FP8 转换/解码与输出反置换成本、降低
  fixpipe 等待与 AIC/AIV 同步开销，并在保持 bit-equal 的前提下推进
  原生量化路径边界评估以及 Indexer/TopK、投影与单内核全融合目标。
