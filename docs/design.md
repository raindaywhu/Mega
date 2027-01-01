# 从单流超级核到高吞吐的静态 MPMD Attention

> 此文保留起始版本的设计、源码对照与假设。H32 的实际预算、现行精度和设备改造以[详细设计](DETAILED_DESIGN.md)为准，进度见[工作计划](WORK_PLAN.md)。

## 融合边界与几个已有实现

这里的工作单位是一条已取得稀疏索引的 Decode query 的一组本地头。高并发时，许多请求可以独立推进。先用这些独立任务填满计算资源，再验证每组能否摊薄 KV 搬运。第一轮刻意不把 TopK、投影或 MoE 的全局依赖带进来，便于分清取数、计算、等待和缓存各自的代价。

下表记录开发时检查的公开代码快照。链接固定到相应版本。实现使用自写的设备程序、调度生成器与主机测试，不依赖下列项目的运行时。

| 对照 | 已有能力 | Mega 采用的设计和差距 |
| --- | --- | --- |
| [TPOT41 单流引擎](https://github.com/yanghaomai/tpot41/blob/ee1145ea38cc7a99c7448c537344df2ae72f7986/README.md) | Draft、主干验证和首尾阶段跨层驻留，针对单流投机推理组织两个超级核 | 本版只覆盖一层的 Attention 核心。以多请求的并行工作量为主，尚无跨层权重复用、通信、投机采样与整图收益 |
| [TPOT41 Attention](https://github.com/yanghaomai/tpot41/blob/ee1145ea38cc7a99c7448c537344df2ae72f7986/csrc/attn_normal.asc#L3087-L3240) 和 [Pair B](https://github.com/yanghaomai/tpot41/blob/ee1145ea38cc7a99c7448c537344df2ae72f7986/csrc/super_target_pair_b.asc#L41-L129) | Fixpipe 分行送两个 AIV、概率回 L1、L0 乒乓、冷代码预取以及跨阶段叠加 | 保留 QK 与 PV 的片上交接。主路径独立拿一个 AIV 做分页搬运，另一 AIV 计算全部头的 Softmax。后者有可能成为新瓶颈。未验证指令缓存行为 |
| [PyPTO 显式分工](https://github.com/hw-native-sys/pypto/blob/a097ec701ae76d70725049acc6ced70d993be76e/docs/zh/dev/passes/25-lower_auto_vector_split.md) 和 [Ascend 编译流程](https://github.com/hw-native-sys/pypto/blob/a097ec701ae76d70725049acc6ced70d993be76e/src/backend/ascend/ascend_lowering_passes.cpp) | 可显式写每个 lane 的工作，混合计算拆成 AIC 与 AIV；另有缓冲规划、复用和调度变换 | 同样把角色写清楚。本版手工约束地址和依赖，仅对少量计划离线检查，没有通用 IR 和自动内存规划。未来可将验证过的计划映射回 DSL |
| [PyPTO 跨核流水](https://github.com/hw-native-sys/pypto/blob/a097ec701ae76d70725049acc6ced70d993be76e/docs/zh/dev/passes/31-skew_cross_core_pipeline.md) | 符合条件的生产者可前移，消费者或多往返路径有条件限制 | 本版显式列出取页、QK、Softmax、PV 和归并的多条依赖，允许在三槽 KV 环上去掉每对 tile 的等待。需比较相同输入和相同搬运边界 |
| [pypto-lib 角色拆分](https://github.com/hw-native-sys/pypto-lib/blob/e3d0c655325e10571bb55eefc5f94987de272d42/models/deepseek_v4_1_flash_lowlat/qkv_proj_rope.py#L764-L831) 和 [TP8 模型实现](https://github.com/hw-native-sys/pypto-lib/blob/e3d0c655325e10571bb55eefc5f94987de272d42/models/deepseek_v4_1_flash_lowlat/kernels/mega_mesh_reuse_attn_tp8.cpp#L669-L713) | 已有不同 AIV 做旋转和 TopK，以及压缩路、窗口路的并行 Softmax。模型核还包含更多投影和通信环节 | 分工本身已有先例。这里验证的是将 AIV1 长期留给不同请求的离散取数能否提升大批量吞吐，减少分支间部分结果交接 |
| [vLLM-Ascend V4.1](https://github.com/vllm-project/vllm-ascend/blob/a90d5f488570967222111478e6433c212c327669/vllm_ascend/attention/dsa_v41.py#L889-L974) 和 [A5 QSMLA](https://github.com/vllm-project/vllm-ascend/blob/a90d5f488570967222111478e6433c212c327669/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py#L246-L323) | 依缓存后端选择 QSMLA 或 SparseFlashMLA，处理可变长度、页表、索引、sink、scale、量化与元数据 | 采用相同的双路共享 KV 数学边界，提供逻辑行到物理行转换和单步回放。线上混合精度、复杂 mask、图回放和连续批处理适配仍有明显差距 |

## 静态决定什么

[生成器](../plans/generate.py) 在编译前指定角色、发射顺序、缓冲深度、每对 tile 结束时是否等待及 L0 复用方式。C++ 模板为各计划分别实例化，启动前选定计划和分组。设备端没有跨组工作队列。实际批量、页表、有效长度、物理行号与数据仍可变化。硬件负责放置逻辑 block，源码不绑物理核号。

令 T 为当前卡的真实查询行数，H 为本地头数，G 取 8 或 16。启动 T × H/G 个逻辑组，第 b 组处理第 floor(b / (H/G)) 行和第 b mod (H/G) 个头组。同一请求的不同头组会重复加载相同 KV。所有组独立完成一整行的选中集合，避免切 K 后跨组交换部分结果。小批量时这种映射可能并行度不足。

| 角色 | 在同一组里按固定顺序复用的资源 | 何时等待 |
| --- | --- | --- |
| AIV1 | 读物理行号，按 16 行条带合并连续 GM 读取，UB 转 NZ 写入 L1。无效行复用一份零向量 | 循环覆盖 L1 槽位前等 AIC 完成旧 PV |
| AIC | Q 常驻 L1。QK 与 PV 共用同一份 KV，复用 L0A/B。分数与乘积由 Fixpipe 直接写入 AIV0 的两个 UB 槽 | QK 前等 KV，PV 前等概率。部分计划还等待本对归并 |
| AIV0 | 生成有效掩码，逐头做局部 Softmax。概率回传 L1，FP32 分子与统计量留在 UB，最后一次写出结果 | 算概率前等分数，累计前等 PV |

### 五种可以单独运行的计划

Q 表示 QK，F 表示局部 Softmax，P 表示 PV，U 表示在线归并。数字表示一对中的相对位置。

| 计划 | AIC | AIV0 | KV 槽数 | 对间等待 | L0 |
| --- | --- | --- | ---: | --- | --- |
| serial | Q0 P0 Q1 P1 | F0 U0 F1 U1 | 1 | 有 | 单缓冲 |
| paired | Q0 Q1 P0 P1 | F0 F1 U0 U1 | 2 | 有 | 单缓冲 |
| lookahead | 同 paired | 同 paired | 3 | 有 | 单缓冲 |
| streamed | 同 paired | 同 paired | 3 | 无 | 单缓冲 |
| pingpong | 同 paired | 同 paired | 3 | 无 | 双缓冲 |

`serial` 仍然使用同一分页加载程序。第二行同时改变发射顺序与容量，单槽下若先做两次 QK，会因 P0 无法释放槽位而死锁。第三槽允许 AIV1 在 P0 完成之前准备下一对的首块。去除对间等待后，AIC 可以在上一对归并完成前开始下一次 QK。最后一行再使 MTE1 有机会与矩阵计算重叠。每一项都是需要测量的假设。

### 片上存储与事件

主路径 L1 的 Q 区从 0 开始，按 16 行分配 16 KiB。两个 P 槽从 16 KiB 开始，各 4 KiB。KV 从 32 KiB 开始，每槽 128 KiB，因此三槽上界为 416 KiB。L0C 为分数和分片 PV 预留共 80 KiB。双缓冲的 L0A、L0B 分别占 8、64 KiB。AIV0 的 UB 按最大 16 头布局，分数从 0、概率从 16 KiB、掩码从 24 KiB、PV 从 28 KiB、FP32 状态从 92 KiB 开始，最高到 125 KiB。AIV1 的 UB 前 18 KiB 内放行号、条带和零向量。以上是源码地址范围，仍需查编译报告和真机有效容量。

AIV0 的分数、概率、乘积分别使用事件 1–2、3–4、5–6，事件 7 对应可选的对间等待。AIV1 的 8–10 通知填好 KV，11–13 归还槽位，AIC 对该 lane 的编号加 16。最后一次使用不产生多余归还事件。对间不等待的方案依赖以下三条先后关系。

- 下一对 Q 覆盖分数之前，上一对 P 已等待 F 发布概率。
- 下一对 F 写概率之前，上一对 U 已收到 P 的乘积。
- 下一对 P 回写乘积之前，必须取得下一对 F 发布的概率，前一对 U 已消费旧结果。

生成器对 1、2、3、7、17 对展开依赖图，检查环与双槽覆盖。主机测试用三条线程执行同一份计算和事件代码，检查未匹配、重复、超时与遗留事件。局部 DMA 在主机上立即完成，这些检查无法证明真实管线的可见性和进度。

## 数值与接口

Q 为 BF16 [T,H,512]，SWA 和压缩 KV 为 BF16 [页数,页长,1,512]，允许两路页长不同，K 与 V 共用同一行。sink 为每头一个 FP32 数。输入需有限，缩放后有效分数及 sink 应远高于掩码哨兵 −1e30。输出 FP32 与 Q 同形。启动前每个请求提供一个 int32 物理行号向量。第一块放最多 128 个压缩行，第二块固定放窗口，随后放剩余压缩行，最后按 256 行补齐。负值和越界位置屏蔽。重复行按出现次数计入。调用方负责因果可见性和去重策略。

对每个 tile 的有效行，令 `s = scale × QKᵀ`、`m = max(s)`、`p = exp(s − m)`。计算 `z = sum(p)` 和 `u = BF16(p) × V`，乘积以 FP32 累加。空 tile 的质量和分子均为零。两块合并时取共同最大值 M，把各自的 z 和 u 乘以 exp(m − M) 再相加。最后将 sink 当作一个值向量为零的额外位置，仅一次纳入最大值与分母。全屏蔽查询返回零。BF16 概率舍入与浮点归约顺序会导致和全 FP32 有差异。

`DualBank` 是预先收集 KV 的对照，两个 AIV 各算一条分支，最终经 GM 暂存一份部分结果。它和分页主路径的搬运范围不同，验证脚本只对分页方案计时。

## 高吞吐优先级

以 T=64、H=64、每行有效 512 个压缩位置及 128 个窗口位置为例。按当前成对布局每行实际发射 6 个 tile，最后 128 行为空。每块有 4 次 QK 的 MMAD 和 4 次 PV 的 MMAD。下表来自源码工作量公式，按所有查询均有 640 个有效位置计算。

| 每组头数 | 逻辑组 | 所选 KV 请求字节 | MMAD 次数 |
| ---: | ---: | ---: | ---: |
| 8 | 512 | 320 MiB | 24,576 |
| 16 | 256 | 160 MiB | 12,288 |

两种方案的 MMAD 均以 16 行发射。用满 16 行减少了填充和重复请求，但 AIV0 每组的工作翻倍，且组数下降。表中没有计算 L2 命中、其他读写和排队，实际 HBM 流量与耗时需要独立测量。H=8 时不能把不同请求并成同一矩阵复用 KV。

1. 先看 H=16/64、大批量下的有效查询行吞吐与 P95，核查 H=8 对照。若更多头减少了读请求而时延无改善，查 AIV0 等待和实际并发度。
2. 若 AIC 长期等待填槽，优先把 [A5 混合量化格式](https://github.com/vllm-project/vllm-ascend/blob/a90d5f488570967222111478e6433c212c327669/csrc/attention/kv_compress_epilog_v2/README.md) 的解包与缩放移入 AIV1，比较带宽节省与新增指令。还要测条带双缓冲和连续页直达 L1。
3. 若有效行比例偏低，先按真实活跃长度分桶或生成奇数尾块，消除整块补齐带来的 MMAD。若分桶增加发射次数，应比较整轮用时。
4. 实现原生量化和页表接入后，在同一 vLLM 引擎内用原生 QSMLA 作基线。再依据算子时间线决定是否向前融合索引或向后融合投影，记录指令段体积与取指等待。当前没有可承诺的加速比。
