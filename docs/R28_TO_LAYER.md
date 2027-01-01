# 从 Round 28 到完整 Attention 层

## 先形成整层参照，再决定融合顺序

下一轮主指标改为**一层 Decode Attention 从输入 hidden_states 到输出投影完成的耗时、质量和吞吐**。保留 QSMLA 配对实验作为定位工具。先用真实社区组件接通整层，单独替换中间的双路 Attention。只在测到边界开销和数据复用机会后，把相邻阶段并入静态 MPMD 程序。最终按相同质量和 TTFT、TPOT 限制下的有效输出 token/s/卡验收。

本分支从 [main 的 fd218d1](https://github.com/raindaywhu/Mega/commit/fd218d1d03976dbe9bff2fe7b1487d1d916a327d) 派生。新增 packed 对照工具与 H64 调度检查，保留主线设备程序。下文的整层接入是下一步工作，当前对照工具仍以已生成的索引为起点。

## 1. 已有证据

| 记录 | 已完成 | 结论边界 |
| --- | --- | --- |
| [R4](round4.md) → [R5](round5.md) | BF16 核心 137.67 → 76.34 µs。每个 team 用两组 32 头共享同一 KV，PV 结果按 128 列流式合并 | 可以减少取数和波数，不能按 H64 推断所有 B 都有同样收益 |
| [R6](round6.md) | 原生 QSMLA 950DT，B64、S1=1、H64、128+512。profiler 中位数 24.14 µs，Graph Event P50 29.14 µs，eager 669.73 µs | node16，常量 KV、随机稀疏索引。eager 受主机开销主导。metadata 同步 wall 59.04 µs 单列，不能按每层直接相加 |
| [R7](round7.md)–[R11](round11.md) | 优化 BF16 NZ 布局、取数与地址预取，保留负结果 | 仅用作资源定位 |
| [R12](round12.md)–[R20](round20.md) | 从字节解码和向量验证推进到一次混合启动直接读取 MXFP4 与 MXFP8 页，入口 mega_paged_q | 已有片上解包，仍需输入物理 slots，输出 FP32 |
| [R21](round21.md)–[R25](round25.md) | scale 向量化、批量解码、Q/KV/输出共享 D 维物理排列。R24→R25 packed kernel 中位数 171.49 → 73.39 µs | 跨阶段改变布局的收益大于最近几轮局部微调。不能假设继续扩大融合一定有收益 |
| [R26](round26.md)–[R28](round28.md) | 半区 NZ 搬运、BF16 scale gather、双缓冲预取。R28 packed profiler 中位数 66.18 µs、Event P50 88.76 µs。另一个 BF16 吞吐套件 P50 58.434 µs | node20。不同脚本的三组时间不能相互代替。120 次 packed 校验的记录在 R28，原脚本未随主线入仓 |

R28 与 R6 的 profiler 中位数相差 42.04 µs，约 2.74 倍。跨节点、跨输入、跨版本的数据只能提示风险。把两边放到同一份随机 packed 页、同一张卡、同一模式下重测后，用配对结果替换此估算。若仍相差约 42 µs，扩大融合至少要从实际关键路径净省同等时间，才能追平。涉及异步等待时，直接看完整 forward 的时间差。

R28 中 FIXPIPE 平均 49.23 µs，AIV Vector 26.23 µs，MTE2 11.69 µs。不同流水可重叠。R25 的物理置换也使 FIXPIPE 计数大幅变化，不能把它直接当成独立可消除的搬运时间。优先看等待由谁造成，再测减少数据量、缓冲复用或提前准备的净收益。

## 2. 本分支可直接测的范围

| 字段 | 入口 | 计时内的工作 |
| --- | --- | --- |
| native | vLLM 社区封装，metadata 提前生成 | 双路逻辑索引和 packed 页，经原生算子到 BF16 输出 |
| mega_core | 相同 packed 页，预先算好的同一批物理 slots | H64 mega_paged_q 含片上反量化，FP32 输出。用于拆分成本 |
| mega_packed | [PackedDecode](../mega/packed_decode.py) | 两路逻辑索引、长度、计数及页表转 slots，H64 mega_paged_q，FP32 转 BF16。完整调用仍有独立的映射和转换操作 |

**仅 native 和 mega_packed 用于判断当前接口差距。** 两者复用完全相同的量化输入、Q、sink、索引和页表。默认使用社区 kv_compress_epilog_v2 写入滑窗 544 B（MXFP8 G32 + BF16 scale）和压缩 320 B（MXFP4 G16 + BF16 scale）。读回实际字节再做 CPU 参考。两种 Mega 调用用同一内核，检查物理行完全一致及转 BF16 后逐位相等。对独立稠密参考以及 native 对 packed 暂用 atol/rtol 0.02/0.02 筛查，另看误差分布。重复执行、捕获、压力前后检查一致性，捕获后改 Q 并污染 slots，避免旧数据造成假通过。CPU 模型会预解码，不能验证设备的向量指令与真实 DMA。

全程固定 B=T，每请求单 query，无图 padding、无投机行，页大小 128，双路显式索引。full 每请求 128+512，r4 含末条 17 行短窗口、空压缩和首条仅 511 个压缩位置。long2 将选中位置分散到原长 128K 或 256K 的合成页表，按二倍压缩，未选择的行未填充。它只能测地址跨度。计时不含写缓存、Indexer、TopK、原生任务表生成、图捕获、模型投影及 JIT。脚本设置 TASK_QUEUE_ENABLE=0 保证同流原始启动有序，整层测试另核对实际服务设置。

### 上板步骤

使用加载了 CANN、配套 torch_npu、cann_ops_transformer、DSL、vLLM 和 vLLM-Ascend C++ 扩展的隔离 950DT。先记录 git rev-parse HEAD、驱动固件、空闲卡状态、频率、镜像和各包版本。可通过 MEGA_STACK_ID 和 MEGA_CANN_VERSION 补充环境标签。

```bash
git clone -b bench/r28-qsmla https://github.com/raindaywhu/Mega.git
cd Mega
python plans/generate.py --check --show-roles
bash scripts/qsmla.sh native --device 0 --case full --mode eager --samples 30 --burst 1
bash scripts/qsmla.sh npu --device 0 --case both --mode eager --samples 30 --burst 1
bash scripts/qsmla_series.sh 0 both graph 64
```

任一步失败先保存首个异常、软件栈及日志。图捕获失败只报告 eager，不把两种计时混算。series 编译一次并以三个种子分进程运行，正逆交错各 30 轮，每区间单发。检查 results/series-*/summary.json 和子目录的 status、run.log、report.json。结果 schema 为 2，聚合拒绝早期 H32、错误 ABI、不同构建或版本和混入的主机数据。native_over_mega.mega_packed 的 P50 比值大于 1 表示候选较快，尾延迟需另看。原始数据保存在授权环境，仅回传脱敏结果。

先复测 B64，再扫描 B16/32/96/128。CPU 可以跑功能检查。单独采集未挂 profiler 时的 Event 和挂 profiler 时的整段时间线，不能以主核时间替代整段耗时。

```bash
bash scripts/qsmla.sh host --batch 64
bash scripts/qsmla_series.sh 0 long2 graph 64 131072
bash scripts/qsmla_series.sh 0 long2 graph 64 262144
for b in 16 32 96 128; do bash scripts/qsmla_series.sh 0 full graph "$b" || break; done
```

## 3. 下一轮整层原型

参照 [vLLM-Ascend 51133d9 的 AscendDSAV41Impl.forward](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/attention/dsa_v41.py#L976-L1026) 和 [qsmla 封装](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py#L246-L293)。先锁定真实 checkpoint、TP1、单个产生索引的 C2 层、B64、S1=1。模型入口使用真实 hidden_states、positions、cache 和元数据。准备两个独立的相同初始状态，或每轮恢复写入的 KV、压缩器环状态、共享索引、长度和输出。禁止在已经由 A 修改过的缓存上直接跑 B。

| 路径 | 应保留的工作 | 只改变一个变量 |
| --- | --- | --- |
| A 原生整层 | 输入投影、RoPE、压缩与 KV 更新、索引选择、原生 QSMLA、逆 RoPE、输出投影 | 固定现有社区后端，完成正确性和图基线 |
| B 替换核心 | 与 A 共用相同前后处理实现和初始数据 | 在两路逻辑索引已生成处接 PackedDecode。绑定固定地址，更新内容，记录回退率。把 slots 与 BF16 转换全部计入 |
| C 融合候选 | 与 A/B 相同的输入、输出与状态副作用 | 每轮只消除一项实测瓶颈，同时保留原生 QSMLA 搭配优化前后处理的对照，以分离收益来源 |

先 eager 比较 Q、已写入缓存字节、逻辑 TopK 及有效数、两路 Attention 输出、最终 hidden_states。至少再推进一步，检查前一轮缓存写入是否正确。再测整图，完整保留生成 metadata 的依赖、图外等待、回退和输出转换。补一组索引生产层到复用层的连续回放，避免把重复索引工作错误计入每层。纯窗口、无选择、投机多行与 padding 形状先明确走原生，按真实命中层数加权。真实用户数据、激活和缓存不得入仓。

### 如何选下一项实现

1. 若映射、输出转换或两者导致的图碎片显著，先合并逻辑转物理和 BF16 写回。保留现有物理 slots 入口作对照。
2. 若核心本身落后，先复核同样本的 FIXPIPE 发射、PV 两半块的四次列块交接、AIV0 归并与 ACK 等待。测一个改变交接粒度或活跃区间的变体，保留 FP32 状态。对照原生的实际数据布局，禁止直接降低量化精度换速度。
3. 若 Indexer 与 TopK 是主要瓶颈，先比较社区选择加原生 QSMLA 与优化选择加原生 QSMLA。只在最终逻辑 ID 确认后消费，保留并列顺序、压缩可见性和跨层复用。若同一 Cube 或 Vector 资源已满，按依赖分时复用，不假定两项工作能并发隐藏。
4. 若前后布局转换主导，试验从 Q 生成端直接产出核心需要的排列，或由逆 RoPE 读取内部排列。核对旋转维度、顺序及后续消费者，量化格式遵循对应社区算子。只在真实整层净收益可复现时保留。
5. 再接多层、DSpark 与真实并发。报告相同 SLO 下有效 token/s/卡、TTFT/TPOT P95、排队、接受率、质量、峰值内存和回退。若强行单核使整层变慢，保留分阶段实现作为生产对照，继续定位更合适的融合边界。

### 调度与交接

[调度生成器](../plans/generate.py)对单组与双半块分别检查。H64 的 AIC 在同一 KV 上依序计算两半头组的 QK 和 PV，AIV0 分时做概率与归并，AIV1 在 Q 准备完成后逐块供数。只有第一半等待 FILLED，第二半 PV 完成后归还一次 RELEASED。新增任务必须有明确角色、实际前驱、最后使用者和释放位置。图中只验证逻辑任务链，四个 PV 子块、异步 DMA、L1 端口、HBM 和 L2 的竞争仍需事件追踪和板上分时对照。双缓冲预取不能当作另一套可用的计算核。

下一轮记录建议为 docs/round29.md 或后续空闲编号。写明基线和候选 SHA、负责人、唯一变量、层类型、输入和环境摘要、正确性、三组种子的整段 P50/P95、时间线、失败与回退、保留或拒绝原因、下一条命令。已有工作计划和实验模板在 [早期对照分支](https://github.com/raindaywhu/Mega/blob/100b3443376ae8274d59d04c138b8ccefd233c62/docs/experiments/TEMPLATE.md)，其 H32 和外部解包的状态说明已过时。
