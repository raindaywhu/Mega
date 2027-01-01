# Round 23 — 打包解码内联 BF16 scale，移除独立 scale 展开

Round 22（commit `e09d874`）的打包路径 p50 约 207 µs，profile 中
`aiv_vec_time` 仍约 91 µs，瓶颈是每行 16/32 个 BF16 group scale 先展开到
FP32 `Scales` 缓冲、再在 decode 中读取；另外每个半块还有一次
`PIPE_V` 内的 `asc_sync_pipe`/展开调用。本轮把 scale 读取直接内联到
`decode_fp8_rows_vf` / `decode_fp4_rows_vf`：

- **FP8（544 B/行）**：不再读展开的 float scale；在行尾 raw BF16 scale 上
  用 `asc_loadalign_brc_elem` + `asc_bfloat162float(EVEN)` 广播，按
  `idx<16/32/48` 三段 `asc_select` 直接生成每个 chunk 的 `s0/s1`；
- **FP4（320 B/行）**：整行 32 个 BF16 scale 一次 `asc_loadalign`，
  EVEN/ODD 转 FP32 后两级 `asc_intlv` 得到重复 scale 向量；
- `stage_pages_packed` 中删除 `expand_fp8_scales_vf` /
  `expand_fp4_scales_vf` 调用以及紧随的 `asc_sync_pipe(PIPE_V)`；
- 数据流保持 `MTE2→V` 同步，UB 布局/行宽/五计划顺序与 BF16 主路径不变。

## 验证

- `build.sh host` + `build.sh npu` 通过。
- Host：`pytest -q` **46 passed**（14.42 s）。
- NPU：5 计划 × 4 种宽度组合（320/320、544/544、320/544、544/320）×
  tail 有效/无效共 **40 次启动全部通过**；计划间 bit-equal，
  maxdiff 0.00191–0.00250，NaN=0（与 Round 21/22 数值完全一致）。
- BF16 主路径/ABI/五计划未改。

## 950DT profiling（64 tokens × 64 heads × topk 512，pingpong，node20 card0）

同一构建环境、同一脚本对照（`profile_r22_packed` vs `profile_r23_packed`，
各 30 个 kernel 样本）：

| 指标（kernel median/mean） | Round 22 | Round 23 | 变化 |
|---|---:|---:|---:|
| kernel duration median | 184.62 µs | **182.48 µs** | −1.16% |
| `aiv_vec_time` mean | 91.06 µs | **89.94 µs** | −1.2% |
| `aic_fixpipe_time` mean | 170.13 µs | **167.98 µs** | −1.3% |
| `aiv_scalar_time` mean | 14.46 µs | 14.44 µs | ≈ |
| `aiv_mte2_time` mean | 10.38 µs | 10.39 µs | ≈ |
| `aiv_mte3_time` mean | 5.82 µs | 5.81 µs | ≈ |

同脚本 `packed_bench.py` 单次 Event p50：

| 路径 | Round 22（同机复测） | Round 23 第一次 | Round 23 第二次 |
|---|---:|---:|---:|
| BF16 staging | 79.24 µs | 80.75 µs | 80.07 µs |
| 打包 MXFP | 207.15 µs | 208.23 µs | **205.89 µs** |
| 打包/BF16 | 2.61× | 2.58× | 2.57× |

Event p50 在 ±1–2 µs 内波动（打包路径约 206–208 µs），profiler kernel
时间则稳定下降约 2.1 µs；本轮收益仍受限于 decode 向量指令数本身和
每 tile 的 FP32 fixpipe 等待（fixpipe 168 µs 中大部分是等 AIV1 供数）。

## 结论

- 内联 BF16 scale 是正向改动：profile kernel 从 184.62 降到 182.48 µs，
  `aiv_vec` 从 91.06 降到 89.94 µs；40 次 bit-equal 验证通过，保留；
- 打包路径仍比 BF16 staging 慢约 2.6×，离原生 QSMLA 24 µs 基线仍有
  数量级差距；
- 下一步（Round 24）：继续压缩向量 decode 指令数（减少每 chunk 的
  broadcast/select/算术操作、复用已加载 scale、评估 FP8/FP4 半块
  流水与更宽解码分块），并清理已不再使用的 `Scales` UB 缓冲区以释放
  空间/带宽；随后仍需解决 FP32 fixpipe 回写结构，最后推进
  Indexer/TopK、量化解包、投影的全融合。
