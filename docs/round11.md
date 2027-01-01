# Round 11 — AIC 直读 KV、非对称 staging 与合并 PV 的负向试验

Round 10 基线（commit `09dfed0`）：h64 快速 profiling duration 55.98 µs，
fixpipe 41.2 µs、MTE1 22.8 µs、vec 20.1 µs、MTE3 12.5 µs、MTE2 10.4 µs、scalar 10.8 µs。
本轮围绕 AIV1 staging 关键路径与 AIC fixpipe 分别做了四个独立原型，均未超过基线，未合入代码。

| 变体 | 思路 | h64 duration (mean) | 关键观测 | 结论 |
|---|---|---:|---|---|
| `aic64` | 取消 AIV1 staging，由 AIC `asc_copy_gm2l1_nd2nz` 按连续 run 直接 gather 到 L1（旧 R4 原型适配 Rows64/双半区） | 262.88 µs | AIC scalar 53 µs（逐行 GM 读取 slot id + 逐 run 发 ND2NZ），MTE2 串行化 | 拒绝 |
| `ratio80` | staging UB 转换 80 行 / 面板 48 行（对称 64/64 之外的另一个非对称点） | 56.88 µs | vec 21.77、MTE3 12.46、fixpipe 41.01 | 拒绝（对称 50/50 仍最优） |
| `run64` | 将相邻槽位成对合并扩展为任意长度连续 run 合并 | 67.07 µs | AIV scalar 25.28、MTE2 21.91（数据相关 while 扫描 UB id 使标量暴涨） | 拒绝 |
| `comb64` | PV 由两次 M32×N128 改为一次 M64×N64、8 个输出块；L0C 一次写 64×64 FP32 | 73.41 µs | fixpipe 64.88 µs、AIV scalar 31.57（合并两块 state、8 次等待）、vec 11.65 | 拒绝（fixpipe 同为 8 次 16 KiB 传输，但 M64×N64 形状吞吐更差） |

`comb64` 期间修正了两个设备语义点，记录供后续参考：
- `asc_copy_l12l0b_transpose` 目标 `dst_stride` 必须等于 `k_step`（本次 k_step=4 → dst_stride=4；原先沿用 8 导致 PV 结果错乱，NPU maxdiff 0.37）。
- 合并 PV 的 `asc_copy_l0c2ub(Cols=64, Rows=64, dst_stride=64, src_stride=64, DUAL_DST_DISABLE, enable_nz2nd=true)` 写回行主序 UB 与 AIV 合并布局一致；修正 dst_stride 后五条路径 NPU 均 bit-equal（maxdiff 0.00034）。

结论：当前瓶颈仍是 AIV1 staging 的依赖链（连续 UB 转换/面板写 + 标量控制），Fixpipe 形状已接近其字节带宽上限；
本轮无代码变更，Round 10 的成对合并 gather 版本继续保持最优（`git show 09dfed0`）。
