# DeepSeek V4.1-Flash 高吞吐 Decode 的静态 MPMD MegaKernel 详细设计

当前以 950DT、TP1、本地 64 个 Q 头、单共享 KV 头、D=512 为设计点。[工作计划](WORK_PLAN.md)维护进度和决策，[测试手册](QSMLA_AB.md)定义测量。[初版方案](design.md)保留 TPOT41 和 PyPTO 的源码对照。下文将已实现接口与拟开发的设备路径分开，避免将原型结果用作产品验收。

## 1. 服务边界和源码基线

首个落点为压缩索引已生成、窗口和压缩 KV 均可读的双路 Attention。固定 S1=1，B=T=64，每请求一个实际 query。计时起点是两路 packed 页池、逻辑索引、页表、可见长度、Q、sink 和已准备的原生任务表可用。终点是同流 BF16 输出可消费。两边均排除建库、写 KV、选择 TopK、生成 metadata、输入投影和输出投影。将来扩展任一边界，两边同时扩展计时区间。

对照版本为 vLLM-Ascend `51133d998eea` 和 CANN ops-transformer 镜像 `0e0a926eaf6e`。实验以板上实际加载的包为准。用源码理解功能，不能根据主干提交推定现场 wheel 的性能。更新时同步检查 checkpoint、缓存写入、metadata、计算分发、DSL 以及实际图中的算子名。

1. [模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)与[950DT 部署教程](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L26-L35)对应官方 MXFP 权重。配置中 `quant_method=fp8`、`scale_fmt=ue8m0` 与 `expert_dtype=fp4` 并存。`--quantization deepseek_v4_fp8` 是加载和分派入口，不能据此把每个算子固定成同一种位宽。
2. [两套部署后端](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L479-L488)分别是 CANN 默认路径和 FlashMLA + DeepGEMM + DeepSelect。当前 A/B 回答 CANN QSMLA 问题。后者需要单独评估服务竞争力，尤其注意 [FlashMLA 的缓存规格变化](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/models/deepseek_v41/cache_config.py#L106-L154)，避免直接复用另一套 scale 字节。
3. [模型调用](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/attention/dsa_v41.py#L889-L934)进入 [qsmla](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py#L246-L293)。[metadata builder](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/attention/dsa_v41.py#L1934-L2000)按压缩比例提前生成任务表，计算前等待对应的设备事件。[packaged_attention](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/ops/packaged_attention.py#L550-L662)把 metadata 的 1 原样传递，计算的 1 映射为 4，传 `rope_head_dim=64`。测试沿用这一行为。
4. [CANN 分发器](https://github.com/hicann/ops-transformer/blob/0e0a926eaf6ed9d44e41684922dec43cd65f36bb/attention/mixed_quant_sparse_flash_mla/torch_extension/mixed_quant_sparse_flash_mla.py#L441-L535)在 950 上为 mode 4 选 arch35 DSL。不能把 1 原样送入底层计算后称为相同路径。[arch35 定义](https://github.com/hicann/ops-transformer/blob/0e0a926eaf6ed9d44e41684922dec43cd65f36bb/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L178-L222)、[分块流水](https://github.com/hicann/ops-transformer/blob/0e0a926eaf6ed9d44e41684922dec43cd65f36bb/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L3606-L3822)、[地址选择](https://github.com/hicann/ops-transformer/blob/0e0a926eaf6ed9d44e41684922dec43cd65f36bb/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4821-L4874)和[编译特化](https://github.com/hicann/ops-transformer/blob/0e0a926eaf6ed9d44e41684922dec43cd65f36bb/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4913-L4969)是定位基线的入口。符合条件时可按 64 头组织计算，并且已有取数、反量化和地址预处理优化。对本文的连续页、K=128/512、T=64，源码允许本地地址预处理。实际分支需用包版本和 trace 确认。

### 逐算子精度契约

| 范围 | 社区源代码所示配置 | Mega 的处理 |
| --- | --- | --- |
| 路由专家 | [高性能 Decode 模板](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L696-L705)使用 A4W4 routed experts。共享专家、通信和其他模块分别看实现 | 本次不改 MoE。整机 A/B 固定专家内核、权重与激活量化、通信精度和 EP |
| 注意力输入投影 | [Q-A/KV 和 Q-B 的 MXFP8 路径](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/models/deepseek_v41/input_projections.py#L32-L114)使用 K32 和 E8M0，受量化方案与后端条件控制 | 入口是投影及位置处理后的 BF16 Q。扩展投影时记录实际命中的权重、激活、分组和回退。输出投影也按现场分派锁定 |
| Indexer | [Indexer 分支](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/models/deepseek_v41/indexer.py#L240-L262)与[量化实现](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py#L55-L100)有 MXFP4、组 32、E8M0 的索引格式 | 当前输入是最终逻辑 ID。Indexer 的 scale 不能用下两行的 BF16 解释。融合时先逐行校验相同候选 |
| 原始滑窗 ORI | [写缓存](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py#L296-L323) `mxfp8_bf16`，E4M3FN，每组 32，512 B 值 + 16 个 BF16 scale = 544 B | 以 uint8 容器按行存，writer 以 float8 视图写入。每个值乘对应 scale |
| 压缩 CMP | 同一 writer，`mxfp4_bf16`，E2M1，每组 16，256 B 值 + 32 个 BF16 scale = 320 B | 低 4 bit 对应偶数维，高 4 bit 对应奇数维。绝对值表为 0、0.5、1、1.5、2、3、4、6，符号位独立 |
| Attention 数学 | 两路共一个 softmax 与 sink，Q 和最终输出 BF16，sink 为 FP32 | 当前主核 BF16 矩阵输入、FP32 累加和状态、BF16 概率进入 PV、FP32 写出。packed 路径计入转 BF16 的时间 |

默认调用 `_C_ascend.kv_compress_epilog_v2`，`round_scale=True`、`x_scale=1.0`。读回**实际写入**的字节进行解码并构造参考。CPU 合成量化仅用于格式与功能检查。后续所有加速实验固定这些精度、分组、舍入与输出约定。若升级改了任一项，建立新基线，单独复验。

## 2. 数据、数值与正确性

Q 为连续 `BF16[T,64,512]`，KV 为两份 `uint8[pages,128,1,row_bytes]`，布局 TND / PA_BBND。两路索引分别为 `int32[T,1,128]` 和 `int32[T,1,512]`，有效数为 `int32[T,1]`，行内左对齐，填充 -1。页表 `int32[B,max_pages]`，可见长度 `int32[B]`，`cu_seqlens_q=[0,1,...,B]`，sink `FP32[64]`，不返回 LSE。上游负责可见性、因果与重复项语义。当前合成数据页表均已合法分配，未实现对任意损坏页表的服务保护。

逻辑位置 i 对应物理行 `table[b,i//128] * 128 + i%128`。计算地址前检查有效长度与序列边界。未来设备实现还须在读 KV 前检查页号和池上界，大池用 64 位字节偏移，禁止无效 lane 触发越界访问。跨请求共享前缀允许只读别名，不能按物理地址把不同 query 的概率或结果合并。

令有效集合为窗口与压缩两路的拼接，每行 KV 同时充当 K 和 V。单个头的 logit 为 `s_i = dot(q,k_i) / sqrt(512)`，sink logit 为 b，sink 的值向量为零。为数值稳定取 `m = max(b,max_i s_i)`。

```text
out = sum_i exp(s_i - m) * v_i / (exp(b - m) + sum_i exp(s_i - m))
```

每个 128 行块在 FP32 下计算局部最大值、非归一化质量和分子。PV 的概率先舍入到 BF16，分母仍用 FP32。相邻块状态 (m,l,u) 与 (n,r,v) 按以下方式合并。

```text
z = max(m,n)
l_new = exp(m-z)*l + exp(n-z)*r
u_new = exp(m-z)*u + exp(n-z)*v
```

空块贡献为零，不能计算负无穷之差。最后仅加入一次 sink 质量，两路都为空时输出零。以 [FP32 dense 和分块参考](../mega/attention.py)分别校验语义与近似。主机 ISA 按递增 K 累加，`serial_dot=True` 用于复现 BF16 舍入临界值，独立稠密参考继续保留。

[对照输入](../mega/qsmla_inputs.py)在 CPU 解码，按 ORI、CMP 拼接得到独立稠密参考。Mega 采用 CMP0、ORI、CMP1、CMP2、CMP3、填充的顺序。写入后两路相对 L2 上限暂用 0.06 和 0.30 排查格式错误。native、core、packed 对参考以及 packed 对 native 用逐元素 `atol=rtol=0.02` 筛查，另要求 packed 与 core 转 BF16 逐位一致。重复执行、图与 eager、压力前后均检查输出。图捕获后污染输出，改写同一个 Q 再恢复，检测漏捕获和陈旧数据。临界误差先定位到层、头、位置、scale 和归约顺序。以上检查不能替代真实序列、logits 与质量评估。

## 3. 已实现的静态调度

[生成器](../plans/generate.py)离线固定 AIC 和 AIV0 的指令顺序、L1 环深、成对排空和 L0 乒乓。对 1、2、3、7、17 轮展开验证依赖无环、槽位复用有先后关系，生成 [plans.inc](../csrc/plans.inc)。有限展开不能证明所有硬件事件正确，仍需主机和板上多次回绕。运行时只填入形状对应方案、页地址、长度、索引和掩码。框架不能在 tile 之间重新排程。

```mermaid
flowchart TD
    G["AIV1 分页取数和 NZ 搬运"] -->|FILLED| Q["AIC 算 QK"]
    Q -->|FIXPIPE| F["AIV0 计算掩码和概率"]
    F -->|概率写 L1| P["AIC 算 PV"]
    P -->|FIXPIPE| U["AIV0 更新在线状态"]
    P -->|RELEASED| R["AIV1 复用同一 L1 槽"]
    U --> O["末块合入 sink 并写结果"]
```

- [PagedAttention](../mega/attention.py) 将一个 query 的一组头分给一个逻辑 team。`teams=T×H/group_heads`。64×64、组 32 为 128 个 team。32C/64V 用 32 个 1C2V 常驻 block 跑四波。每个 block 以 block 数为步长处理下一组。不同 block 不互等，组间排空避免旧事件污染。
- [AIV1](../csrc/paged.hpp)对 16 行条带交替执行 MTE2 取数和 MTE3 写 L1。连续行合并读取，无效行用零。L1 每槽 128×512 个 BF16。FILLED 表示一槽就绪，AIC 在最后一次使用后仅对将被复用的槽发 RELEASED。环深三时，可在前一块归并期间预取后续块。
- [AIC](../csrc/dual_bank.asc)在 pingpong 方案按 QK0、QK1、PV0、PV1 顺序发射，L0 双缓冲。AIV0 按 F0、F1、U0、U1 消费，F 表示概率计算，U 表示归并。serial、paired、lookahead、streamed 作为控制组逐步隔离槽深、排空与 L0 复用的效果。
- 目前按两个 tile 成对补齐。两个 AIV 各读尾部所有 128 个槽，逐 lane 检查 `0 <= id < bound`，再做水平归约。AIV0 用本组输出前 32 B 临时传标志，经事件 0 交给 AIC，最终结果覆盖该空间。三个角色必须得出相同有效块数，否则存在等待或误跳风险。K=512 的固定全空尾块可在后续专用计划内静态消除，K=513 等仍保留通用判断。

### 独占与分时复用

**排程先消除竞争，确实需要共享时再分时复用。** 同一物理 AIC 或 AIV 一次只负责一个计算任务。静态编排明确前一个使用者何时完成、下一个使用者何时可以开始。禁止把两个争用同一计算单元的任务都当成可以隐藏的时间。

下表是 pingpong 两块为一组时各角色自己的逻辑顺序。各行没有共同时间刻度。Q0 和 P0 之间必须经历 F0。可利用的并行来自三个不同的角色，例如 AIV1 取下一块、AIC 做当前块 QK、AIV0 处理上一块概率，前提是数据已就绪且仍有空间。

| 独占角色 | 实际顺序 | 后续新增任务的约束 |
| --- | --- | --- |
| AIC | QK0 → QK1 → PV0 → PV1 | Indexer 的矩阵乘与 QK、PV 竞争 Cube，按确定的空档分时插入或保持分离 |
| AIV0 | F0 → F1 → U0 → U1 | F 含掩码与概率，U 更新状态。TopK、输出转换或另一半头组必须等前一计算完成 |
| AIV1 | G0 → G1 → G2 → G3 | G 是一条供数链。加入解包后，向量化寻址、解包和格式转换各有先后顺序，不能同时占用同一个 Vector |
| 共享空间与通路 | KV 槽最后一次 PV 使用后交还，临时区在最后一个消费者结束后复用 | L1 端口、GM/L2、跨核拷贝和事件也可能争用，不能只看核的空闲率 |

在[生成器](../plans/generate.py)执行 `python plans/generate.py --check --show-roles`。静态检查对每个逻辑任务计算真实的传递前驱集合。同一独占资源上的任务必须已被程序顺序或有效事件排成单链。任意拓扑排序恰好把两个任务前后打印出来，并不说明设备上有等待关系。没有依赖就报冲突，检查器不会自行补一条设备上不存在的等待边。新加任务应登记唯一的计算角色并扩展事件模型，再生成指令。

共享临时区可通过 `verify(..., extra_exclusive={"scratch": "GF"})` 声明。该例假设 G 和 F 按整个任务持有一块临时区。单 KV 槽时 G1 等 P0，P0 又等 F0，可以分时复用。双槽时 G1 和 F0 无先后保证，必须分开空间或在设备上显式交接。见[冲突回归](../tests/test_plan_resources.py)。这个例子演示约束，当前两个 AIV 的 UB 彼此独立。

**检查范围**为单个 1C2V team 的逻辑计算任务。设备有异步发射，操作返回未必代表所有拷贝完成。条带双缓冲让不同 DMA 通路服务同一条供数链，L0 乒乓也只做数据准备。保留这些已验证的流水，但不把它们当成额外的计算核。若 trace 出现端口或带宽争用，做同形状交错与分时对照，先调整预取距离、错开提交，再考虑最小范围的事件等待。没有证据时不加全局屏障。多个 team 对 HBM、L2 的竞争仍要通过并发扫描和计数器验证。

### 片上限额和吞吐成本

下表使用 [Round 3 布局](round3.md)及现有静态断言。Round 1 曾记录不同 UB 字段，跨板型必须核对编译与实际容量。两个 AIV 的 UB 独立。

| 存储 | 当前 H32 预算 | 约束 |
| --- | --- | --- |
| AIV0 UB | 253,056 / 253,952 B | 只余 896 B。主要是双 PV 和 FP32 在线状态，禁止直接将 MAXR 改成 64 |
| AIV1 UB | 双 16 行 BF16、索引和零行约 34 KiB | 可在本角色验证 packed stripe，不能借用另一 AIV 的 UB 指针 |
| L1 | 442,368 / 524,288 B | 三块各 128 KiB KV，另有 Q 32 KiB 和概率 16 KiB，可用 80 KiB |
| L0C | 163,840 / 262,144 B | 10 个 32×128 FP32 分块，扩大行数前需缩短驻留 |
| L0A / L0B | 16 / 64 KiB，32×128 与 128×128 BF16 各两份 | 各自上限 64 KiB，复查双缓冲与分形 stride |

full 用例每请求读一份选中载荷的字节为 `128×544 + 512×320 = 228 KiB`，B64 共 14.25 MiB。换成 BF16 为 40 MiB，H32 两组各读一次的名义请求量为 80 MiB。两次矩阵乘合计约 `4×64×64×640×512 = 5.37 GFLOP`。这些只统计有效载荷和主体计算，真实 HBM 还受 L2、重用、填充、页表和写回影响。不能按 80/14.25 推断加速。

## 4. 当前实现距离目标的关键断点

[测试入口](../mega/compare_qsmla.py)和 [Bridge](../mega/qsmla_inputs.py)已能用相同参数组织 native、mega_core、mega_packed。Bridge 在设备上用多个 PyTorch 操作做页表转换、字节查表、乘 scale、写紧凑 BF16 页和 slots，再调当前主核，末尾转 BF16。临时展开的索引、额外 GM 写回和启动可能很贵。该分支用于建立正确性对照与现实成本，不能代表下一版片上解包的速度。实际 NPU、社区 writer、CANN JIT 和 NPUGraph 兼容性仍待上板。

与 [TPOT41 / PyPTO / pypto-lib 的版本对照](design.md)相比，Mega 已有静态角色和小规模计划检查，缺少通用编译器的生命周期分析、通信编排和端到端引擎。TPOT41 的跨层常驻是单流优化参考。pypto-lib 已展示双 AIV 分工和更大的模型级融合。这里要验证的增量是多请求满载下减少重复搬运、隐藏流水空洞，在真实访问分布上提高有效吞吐。

## 5. 设备实现提案与消融顺序

### A. 把 packed 输入直接送入 AIV1

增加独立 `mega_paged_quant` 入口和 Python 绑定，保留旧 ABI 作为回归。传两路 uint8 页池、各自页数、页表与表宽、两组索引、有效数、可见长度、Q、sink、BF16 输出和固定 plan。首版限 B=T、每请求一个 query、页 128。模型接入通过显式能力检查选择实现，不支持的形状整次回到原生，报告回退率。对照实验禁止静默回退。

先做物理 slots + packed 解包，独立验证数值。再在 AIV1 加逻辑转物理和连续段合并，AIV0 同步按同一组可见性语义生成掩码。首版对有效 ID 约定已分配页，越界页的安全处理及两角色一致性单测后再开放动态输入。按 16 行条带，两份原始缓冲按最大行宽共 17 KiB，另有 32 KiB BF16 双缓冲。AIV1 在 MTE2 完成后分离 payload 与 scale，ORI 转 E4M3 值，CMP 按偶低奇高解 E2M1，按组广播 BF16 scale 后写 NZ。分开核算索引、查表、暂存、对齐和事件，编译时断言峰值。禁止生成全量 BF16 GM 页池。AIV0 归并后就地分块转 BF16 写出。

每条带的 raw 槽在向量读完后释放，decoded 槽在 MTE3 读完后释放，KV 槽在最后一次 PV 使用后释放。分别定义生产与消费事件，覆盖首次装填、稳态和排空。待比较 8/16/32 行与一、二级预取。先用固定边界消融寻址、解包和输出，再看整体临界路径。若单 AIV1 的解包占满向量管线，试验按阶段静态分配两个 AIV 的方案。

### B. 同一 KV tile 服务 64 个头

先保持 G32 的数学路径和两组独立状态。方案 B1 在一个常驻 team 内共用同一 KV 槽，两组各做 32 头 QK/PV，两个消费者完成后释放，不能在第一组 PV 后覆盖。当前 AIV0 放不下第二份 32×512 的 FP32 状态。先把 PV 双 512 列改成分段到达即合并，测 128/256 列，重新列出每个时刻的 score、概率、两份状态、部分 PV、Q、L0C 和事件生命周期。两份完整 FP32 分子已占 128 KiB。若仍越限，用 B2 把 32 头状态分别放到两个 AIV，两者按固定阶段交替处理解包与归并，先验双目标 FIXPIPE、负载均衡和跨角色等待。两者都不使用全局状态溢出掩盖容量问题。

对照 G32 的四波和 G64 的两波。记录 KV 读取、AIV MTE2/MTE3、向量忙碌、AIC MAC、FIXPIPE、等待、代码段大小和 B16/B64/B128 时延。两波不保证两倍加速。旧版加宽发送与双目的地实验无正收益，新实验只有改变了复用次数或活跃区间才值得做。

### C. 扩展为完整 Attention

先将 K=512 固定五块调度与动态尾块方案比较，检查是否可去掉运行时 GM 标志交接。随后接入 vLLM 的现有索引与任务表准备点，保留图稳定地址，使用真实 layer 输入重放。区分纯滑窗、不同压缩比、产生索引与复用索引的层，不能把每层都当成双路 K512。

评估 Indexer 打分与在线 TopK 时，先固定社区量化和排序规则。各候选块保留局部 K，再按分数与逻辑 ID 的确定性顺序合并。注意跨头聚合、并列分和量化误差。只有最终候选可安全进入 Attention，同一 query 未决的 TopK 不能直接当最终集合。仅当使用不同物理资源时，才让独立 query 的打分或选择与上一组 Attention 并行。若共用 Cube 或 Vector，固定分时时隙并核算挤占的原有工作。以相同输入比较现有原生整段、融合打分选择 + 原生 Attention、完整静态实现三种边界。额外筛选、同步和工作区都计入。

再评估 RoPE、KV 写入与 Q/O 投影。逐段测去除的 GM 往返和启动、增加的同步、权重读取、指令缓存与寄存器压力。若投影 GEMM 利用率下降，保留独立最优投影。跨层仅在同一批请求的数据依赖、通信、缓存和尾延迟均能验证后立项。以同样的服务 SLO 比较整机每卡有效输出 token/s。
