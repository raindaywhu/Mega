# Round 25 — 打包路径置换物理布局，消除 decode 重排网络

Round 24（commit `fa434be`）后，打包 MXFP profile 中 `aiv_vec_time`
70.07 µs、`aic_fixpipe_time` 157.21 µs。向量侧 FP8/FP4 decode 仍要把
各 quarter 输出重新交错成 row-major（FP8 每 chunk 4 次 `asc_intlv`，
FP4 每行 16 次 `asc_intlv` + 12 次 BF16↔FP32 转换），且 AIC 仍以
`load_nz` 读 Q。本轮让 **Q、解码 KV、输出 state 共用一套物理 D 置换**，
decode 直接写出置换后的 NZ 面板，不再重建 row-major：

- **物理列置换 P8'**（每个 256 列半区独立）：128 个 BF16 pair 中，
  偶数 pair 依次排到前 128 列（physical pair `q` = 原 pair `2q`），
  奇数 pair 依次排到后 128 列（physical pair `64+q` = 原 pair `2q+1`）；
  Q 侧用 `asc_deintlv(vector_uint32_t)` 一次完成 pair 偶/奇分离；
- **FP8 解码**：`decode_fp8_rows_vf` 直接交错 `q0/q1`、`q2/q3` 与
  `asc_float2bfloat16_rn` EVEN/ODD 输出，每 chunk 仅 1 次 scale gather、
  4 次 FP32 乘、4 次转换、2 次 `asc_select`、2 次 store，无 `asc_intlv`；
- **FP4 解码**：`decode_fp4_rows_vf` 在 BF16 域复制 scale（2 次 BF16
  `asc_intlv`）并做 4 次 BF16 `asc_mul`，再用 `__builtin_bit_cast` 把
  BF16 pair 视作 `vector_uint32_t`，2 次 pair 级 `asc_intlv`
  （`q0/q2`、`q1/q3`）直接生成 4 个物理 block，4 次 256 B store；
  不再做 12 次 BF16↔FP32 转换与 16 次 FP32 `asc_intlv`；
- **Q 上料**：AIV1 在打包路径从 GM 取该 team 的 Q（最多 64 KiB）到
  复用 UB 临时区（`QTemp=165888`），`permute_q_rows_vf` 按 P8' 置换后
  经 MTE3 strided 面板写直达 L1（Dual 分两半写 `L1Q1`），arrive
  intra event `BANK+4`；AIC 在打包路径以 `asc_sync_intra_wait(PIPE_MTE1,
  BANK+4)` 等 Q，替代 `load_nz`；BF16 主路径仍走原 `load_nz`；
- **输出还原**：AIC 完成后 `unpermute_state_vf` 对 DV state（FP32）
  做 pair 级反交错（`asc_deintlv`/`asc_intlv` 嵌套），再按原样
  UB→GM 写回；BF16 路径不调用；
- **Dual mask 与概率写入**：Dual slot 1 复用 slot 0 的 page mask，
  跳过重复 ids GM→UB 与 `slot_mask`；概率 UB→L1 改为按 16 行块
  `for b<N/16` 从 row-major `probabilities` 做 strided MTE3 面板写，
  替代逐 head 8-burst 拷贝。五计划顺序与数值运算顺序未改。

## 验证

- `build.sh npu` + `build.sh host` 通过。
- Host：`pytest -q` **46 passed**（14.35 s）。
- NPU smoke：`verify.sh npu --device 0 --paged-only` PASS
  （`results/20270101T183853Z-266988/report.json`）。
- NPU matrix：`verify.sh npu --device 0 --suite matrix --replays 5` PASS
  （`results/20270101T183914Z-267155/report.json`），含 bit-equal 检查。
- 打包路径：5 计划 × 4 种宽度组合（320/320、544/544、320/544、544/320）
  × tail 有效/无效共 40 次启动，分别在 `group_heads=64`（Dual）、
  `group_heads=32` 与 `group_heads=8`（非 Dual）各跑一轮，**共 120 次
  全部通过**；计划间 bit-equal，maxdiff 0.00191–0.00233，NaN=0。
- BF16 主路径、ABI、五计划顺序未改。

## 950DT profiling（64 tokens × 64 heads × topk 512，packed，pingpong，node20 card0）

同一脚本（`profile_packed_r25_permfull.py`，30 个 kernel 样本）：

| 指标（kernel） | Round 24 | Round 25 | 变化 |
|---|---:|---:|---:|
| duration mean | 171.48 µs | **73.46 µs** | −57.2% |
| duration median | 171.49 µs | **73.39 µs** | −57.2% |
| `aiv_vec_time` mean | 70.07 µs | **18.29 µs** | −73.9% |
| `aiv_mte3_time` mean | 16.51 µs | **20.35 µs** | +23.3% |
| `aic_fixpipe_time` mean | 157.21 µs | **55.70 µs** | −64.6% |
| `aiv_scalar_time` mean | 13.89 µs | 13.56 µs | −2.4% |
| `aiv_mte2_time` mean | 11.72 µs | 11.72 µs | 0% |

MTE3 增加约 3.8 µs（Q 置换面板写 + 解码行写），向量侧释放约 51.8 µs；
fixpipe 从 157 µs 降至 55.7 µs，AIV1 供数不再是绝对瓶颈。

`packed_bench.py` 单次 Event p50：

| 路径 | Round 24 | Round 25 |
|---|---:|---:|
| BF16 staging | 81.57 µs | 77.33 µs（同机波动/小幅收益） |
| 打包 MXFP | 193.93 µs | **96.12 µs** |
| 打包/BF16 | 2.38× | **1.24×** |

## throughput 14 组 p50（BF16 主路径，final 构建）

`verify.sh npu --device 0 --suite throughput --paged-only --warmup 10
--samples 20 --burst 10 --replays 2` PASS
（`results/20270101T183959Z-267978/report.json`）。BF16 路径中 Dual mask
复用与概率面板写入有改动，14 组最低 p50 与 Round 24 同机基线的差异在
±4% 内（多为噪声，部分小尺寸改善）：

| T | H | TopK | 最低 p50 方案 | p50 (µs) | h16_pingpong (µs) |
|---:|---:|---:|---|---:|---:|
| 16 | 8 | 512 | h8_pingpong | 27.880 | — |
| 32 | 8 | 512 | h8_pingpong | 28.905 | — |
| 64 | 8 | 512 | h8_pingpong | 47.618 | — |
| 128 | 8 | 512 | h8_pingpong | 93.438 | — |
| 16 | 16 | 512 | h16_pingpong | 28.583 | 28.583 |
| 32 | 16 | 512 | h16_pingpong | 29.469 | 29.469 |
| 64 | 16 | 512 | h16_pingpong | 48.803 | 48.803 |
| 128 | 16 | 512 | h16_pingpong | 94.923 | 94.923 |
| 16 | 64 | 512 | h64_pingpong | 31.492 | 95.158 |
| 32 | 64 | 512 | h64_pingpong | 32.542 | 131.397 |
| 64 | 64 | 512 | h64_pingpong | 58.481 | **207.964** |
| 128 | 64 | 512 | h64_pingpong | 113.762 | 411.165 |
| 64 | 16 | 2048 | h16_pingpong | 162.551 | 162.551 |
| 64 | 64 | 2048 | h64_pingpong | 169.807 | 793.506 |

## 已评估未采用

- `asc_fma` 在线 merge（`x = fma(a, state, b*x)`）：CANN 有
  `reg_fused.h` 接口但 host 无 shim，且本轮置换后向量已降至 18.29 µs，
  未纳入；
- `asc_loadalign_brc_datablock` scale 加载：本轮 FP8 gather / FP4 BF16
  域复制已覆盖；
- `nosync`（删去 `slot_mask`/merge 后 `asc_sync_pipe(PIPE_V)`）与
  `ack`（延迟 J<2 ack、末尾 `dual_ack` 等待）：属同步协议风险改动，
  本轮以布局置换取得更大收益，均未采用；
- 诊断变体（无 staging、无 MTE3、无 decode、无 store）仅用于定位，
  未进入源码。

## 结论

- 全路径物理 D 置换为有效改动：profile kernel median
  171.49 → 73.39 µs，packed Event p50 193.93 → **96.12 µs**，
  打包/BF16 比 2.38× → **1.24×**；120 次打包 bit-equal 检查、host 46 项
  与 NPU smoke/matrix 全部通过，保留。
- 打包路径向量时间已降至 18.29 µs，但 BF16 主路径的吞吐仍由 AIC、
  AIV0/AIV1 流水与多 wave 调度决定；下一步（Round 26）在保持 bit-equal
  的前提下继续压缩 AIV0/AIC 同步与修复 `fixpipe`/MTE3 重叠，并推进原生
  QSMLA、Indexer/TopK、量化解包、投影与单内核全融合目标。
