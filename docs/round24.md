# Round 24 — 打包解码 scale gather 与 NZ 转置移至 MTE3

Round 23（commit `7ff269a`）后，打包 MXFP 路径的 profile 中
`aiv_vec_time` 约 89.94 µs、`aiv_mte3_time` 仅 5.81 µs；向量侧同时承担
FP8 scale 生成、解码和 32 份 UB→UB 面板转置，而 MTE3 几乎空闲。本轮做
三项改动：

- **FP8 scale gather**：每行一次 `asc_loadalign` 读取行尾 16 个 BF16
  scale，EVEN/ODD 转 FP32 后一次 `asc_intlv` 得到有序 scale 向量；预先
  构造 4 个 `vector_uint32_t` 索引（`asc_shiftright_scalar` 右移 5 得到
  0..3/4..7/8..11/12..15 各重复 16 次，`asc_int162uint32(EVEN)`），每个
  chunk 用两次 `asc_gather` 生成 `s0/s1`。替代原先每 chunk 8 次
  broadcast load、8 次 BF16→FP32 与 6 次 select；
- **NZ 转置移至 MTE3**：删除向量侧 32 次 `asc_copy_ub2ub` 面板拷贝和
  单次 2 KiB-burst `asc_copy_ub2l1`，改为 MTE3 从 row-major `Rows` 缓冲
  直接做 32 次 strided `asc_copy_ub2l1` 面板写（与 BF16 `stage_pages`
  的 h1 路径一致）；`Rows` 复用前用 MTE3→V 事件保护；
- **清理**：删除未再调用的 `expand_fp8_scales_vf` /
  `expand_fp4_scales_vf` 与打包路径中未使用的 `Scales` / `Nz` UB 常量，
  decode 签名去掉未使用的 scale 指针；数值运算顺序与五计划顺序不变。

## 验证

- `build.sh npu` + `build.sh host` 通过。
- Host：`pytest -q` **46 passed**（14.34 s）。
- NPU smoke：`verify.sh npu --device 0 --paged-only` PASS
  （`results/20270101T173918Z-246726/report.json`）。
- NPU matrix：`verify.sh npu --device 0 --suite matrix --replays 5` PASS
  （`results/20270101T173958Z-247207/report.json`），含 bit-equal 检查。
- 打包路径：5 计划 × 4 种宽度组合（320/320、544/544、320/544、544/320）
  × tail 有效/无效共 **40 次启动全部通过**；计划间 bit-equal，
  maxdiff 0.00191–0.00250，NaN=0（与 Round 23 一致）。
- BF16 主路径、ABI、五计划顺序未改。

## 950DT profiling（64 tokens × 64 heads × topk 512，packed，pingpong，node20 card0）

同一脚本 `profile_packed_r24_final.py`（30 个 kernel 样本）：

| 指标（kernel） | Round 23 | Round 24 | 变化 |
|---|---:|---:|---:|
| duration mean | 184.62 µs | **171.48 µs** | −7.1% |
| duration median | 182.48 µs | **171.49 µs** | −6.0% |
| `aiv_vec_time` mean | 89.94 µs | **70.07 µs** | −22.1% |
| `aiv_mte3_time` mean | 5.81 µs | **16.51 µs** | +184% |
| `aic_fixpipe_time` mean | 167.98 µs | **157.21 µs** | −6.4% |
| `aiv_scalar_time` mean | 14.44 µs | 13.89 µs | −3.8% |
| `aiv_mte2_time` mean | 10.39 µs | 11.72 µs | +12.8% |

注：MTE3 转置增加约 10.7 µs，但向量侧释放约 19.9 µs，向量不再
被 UB→UB 面板拷贝占用；fixpipe 仍约 157 µs，其中主要是等 AIV1 供数，
因此本轮收益上限仍受 fixpipe 等待结构限制。

`packed_bench.py` 单次 Event p50：

| 路径 | Round 23 | Round 24 |
|---|---:|---:|
| BF16 staging | 80.07–80.75 µs | 81.57 µs（同机波动） |
| 打包 MXFP | 205.89–208.23 µs | **193.93 µs** |
| 打包/BF16 | 2.57–2.58× | **2.38×** |

## throughput 14 组 p50（BF16 主路径，final 构建）

`verify.sh npu --device 0 --suite throughput --paged-only --warmup 10
--samples 20 --burst 10 --replays 2` PASS
（`results/20270101T174118Z-248674/report.json`）。BF16 路径未改动，结果
与 Round 23 同机基线在正常波动内。

| T | H | TopK | 最低 p50 方案 | p50 (µs) | h16_pingpong (µs) |
|---:|---:|---:|---|---:|---:|
| 16 | 8 | 512 | h8_pingpong | 29.128 | — |
| 32 | 8 | 512 | h8_pingpong | 29.914 | — |
| 64 | 8 | 512 | h8_pingpong | 46.581 | — |
| 128 | 8 | 512 | h8_pingpong | 95.938 | — |
| 16 | 16 | 512 | h16_pingpong | 29.527 | 29.527 |
| 32 | 16 | 512 | h16_pingpong | 30.608 | 30.608 |
| 64 | 16 | 512 | h16_pingpong | 47.816 | 47.816 |
| 128 | 16 | 512 | h16_pingpong | 93.192 | 93.192 |
| 16 | 64 | 512 | h64_pingpong | 32.431 | 98.738 |
| 32 | 64 | 512 | h64_pingpong | 33.384 | 134.872 |
| 64 | 64 | 512 | h64_pingpong | 57.564 | **208.163** |
| 128 | 64 | 512 | h64_pingpong | 114.946 | 407.048 |
| 64 | 16 | 2048 | h16_pingpong | 161.698 | 161.698 |
| 64 | 64 | 2048 | h64_pingpong | 171.097 | 778.759 |

## 已评估未采用

- **FP4 BF16 域乘法**：用两级 BF16 `asc_intlv` 展开 scale、4 次
  `asc_mul(vector_bfloat16)`，kernel 仅再降约 0.8 µs，且引入与
  `(float*float).bfloat16()` 参考契约的舍入一致性风险，未采用；
- **packed/rows 双缓冲**：仅 Rows 双缓冲与 packed+Rows 全双缓冲相对单
  缓冲均无额外收益（kernel 约 170 µs），未采用；
- **`asc_float2bfloat16_rn_merge` 合并打包**：dav-3510 编译报错 9201
  （接口未定义），退回 `asc_select`。

## 结论

- FP8 scale gather 与 MTE3 NZ 转置为正向改动：profile kernel median
  182.48 → 171.49 µs，packed Event p50 205.89 → 193.93 µs，40 次打包
  bit-equal 检查、host 46 项与 NPU smoke/matrix 全部通过，保留。
- 打包路径仍约 2.38× BF16 staging；下一步（Round 25）继续针对
  fixpipe 157 µs 的等待结构、AIV0/AIV1 信号与流水重叠，以及向量 decode
  的访存/指令延迟；之后推进全融合目标。
