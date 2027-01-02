# Mega v8 主干代码复核与高吞吐实验

复核基线为 [7a297f1](https://github.com/raindaywhu/Mega/commit/7a297f1be93f330da7e54e308d9df757b223c8fe)。目标是 950DT 上 DP8、TP1、EP8，每卡 64 个请求，每步各解码一个 token。普通生成与 DSpark 分开。性能以质量、TTFT 和 TPOT P95 合格时的有效提交输出 token/s/卡为准。

## 40 层完成到了哪里

**40 个层号都有设备计算路径。旧版的 C2 实际绑错缓存，不能把它计为正确的 40 层前向。** 本次修正了绑定、阶段事件回收和部分调度。离线测试可以证明若干数学片段正确、启动参数指向预期地址、控制流包含相应调用。Bisheng 合编、真实权重逐层精度、跨卡重入和吞吐都没有本次实机证据。

沿 [backbone40.asc](../csrc/backbone40.asc) → [decode40](../csrc/target40/backbone_entry.hpp) → [run_expert](../csrc/target40/chain_entry.hpp) 复核。每 rank 的目标入口有一处 `<<<32,0,stream>>>`，内层用同一循环读 40 条记录，所有层都从上一层设备结果继续。每层调用 Attention 前 HC、QKV 与独立 SWA 写入、FlashMLA、Wo、FFN 前 HC、Gate、POD。路由和共享专家分别用原生 W4A4 与 FP8，Gate 为 BF16。POD 包含 dispatch、两段 GEMM、激活、通信和 combine。下一层 HC 消费延迟的 FFN post。L39 在设备端完成最后一次 post、四路合并、RMSNorm 和历史更新。

| 层号 | 长 KV 来源与本层真实工作 | 需要排查的首个结果 |
| --- | --- | --- |
| 0、1 | 仅 SWA。长路长度 0，索引 -1。L0 初始 pre 选第 0 路，L1 做 Engram | embedding 与首个 HC，各层私有 128 行缓存 |
| 2–7 | L2 独立 C2，追加或保存前驱，在线选 Top512。L3–7 复用选择 | L2 与 L3 的 Wo，偶数位置不追加 |
| 8–13 | L8 新的 C2，L9–13 使用它 | L8 和 L2 的页、环、长度独立 |
| 14–19 | L14 先做第二次 Engram，再建第三组 C2 | 与 L1 共用步前历史，post 不重复执行 |
| 20–23 | L20 建 C1，每步追加。全量分数选 Top512 和 2048 个八行块 | 部分页、同分和最后一个有效块 |
| 24–27 | L24 用自己的索引 Q 和 gain，在 L20 的块上首次 gather 与重选 | 紧凑页与原逻辑号一致 |
| 28–31、32–35、36–39 | 每组首层用新 Q 对同一紧凑 K 重选，组内复用，L39 收尾 | L36 的选择传至 L39，最终 history 只前移一次 |

这里有 8 个索引层、32 个普通层。普通层仍执行本层 QKV、Attention 和专家计算。L0/1 空长路、非追加步不写压缩行、普通层跳过重选以及 HC 延迟 post 属于本实现的层型与数据依赖。是否与部署配置完全一致需用逐层参考验证。

## 原实现中会影响结果的地方

1. **四组 KV 实际全指向 L20。** [backbone.py](../mega/target40/backbone.py) 原来的生成式用同一变量当作查询层和源层，条件变成 `layer <= layer`。离线枚举 L0–39 全部返回 20。L20 没有独立的 C2 环，因此三个 C2 还可能落到公共默认环，使用 C1 长度、追加标志和位置编码。旧测试比较各 bank 的内容，却没有检查对应记录选了谁。修复后，CPU 在绑定和镜像两处按独立期望逐列检查。C++ 打包器还会拒绝错误来源、相同缓存首址和 SWA 首址复用。它不判断任意张量切片的区间重叠。静态计划把四对 long/key 分开建模。
2. **默认 dtype 会改变 ABI。** 将 PyTorch 默认浮点类型设为 BF16 时，原来的 Gate 临时区和初始 HC 系数会按两字节分配，设备却按四字节 float 访问。显式指定 FP32，主机回放在 BF16 默认环境构造并核实这四个缓冲。
3. **独立算子的空槽信号跨阶段残留。** 上游的独立 kernel 只需保证本次写完。常驻重入还要对齐下一次入口的初态。`join_grid` 使用组内号 3 和跨 AIV 号 3，两者是不同域。前者与 HC 的 X 环及 POD 的 Linear2 有重叠。按锁定源码的初始发送和每轮收发配对，新增 [retire.hpp](../csrc/target40/retire.hpp)。下表均指本地事件，不能证明远端已读完。
4. **直方图漏检路由交换。** 两个 token 互换专家可保持 384 个专家的计数不变。诊断模式在 Gate 发布后、POD 复用前，额外保留 40 层有序专家 ID 和权重。旧参考可运行，`routes_checked=false` 时须补采。用 [golden.py](../mega/target40/golden.py) 定位首个差异。支持单独采集并逐字节核对 SWA、长 KV、索引新写行和三组环，本步没有追加的 C2 长行与索引行用零占位。只覆盖写集，越界破坏还需用保护区和未写行快照排查。

| 阶段 | AIC 退出前等待 | AIV 退出前等待 |
| --- | --- | --- |
| 两种 HC | 两个子块各自的 UB 空槽 5、6 | 各自的 L1 residual 和 X 空槽 0–4 |
| Gate | 两级 L1、两级 L0，两个子块各自的 0、1，包含未发 GEMM 的组 | 入口已种下两槽，波末归还第 0 槽 |
| POD A4，非 LL、MTE | 2 个 L0、3 个 L1、4 个 scale，AIV0 的 0 与 AIV1 的 1–3 | 两侧 topk，AIV1 的 3 个 pull 槽，两侧 reduce 槽。主干用无 RMS 分支 |

[事件测试](../tests/host/retire.cpp)把锁定的同步 helper 接到事件集合上，验证净余额、方向、重复领取和错误子块。测试输入是人工核算的余额，不能模拟芯片可见性、中断、偏斜和互等。上板若卡住，先查最后完成的阶段、组号、子块、事件方向及已发任务数。修改上游版本、分块或流水级数时同步复核。不要用删除等待来掩盖问题。

## 占位、Host 和验证替身

| 位置 | 当前状态 | 对验收的影响 |
| --- | --- | --- |
| 主干设备循环 | 没有逐层 Host 回调、外供中间 hidden 或零算子替代某层。要现场确认每 rank 的实际 launch trace | 仅覆盖 embedding 到末层归一化隐状态 |
| 模型边界 | 分词、embedding 查表、词表压缩、LM head、采样、请求调度、DSpark 在入口外。没有原始 checkpoint 到全部部署权重的通用适配器 | 不能称为整机生成服务 |
| Host 初始化 | 需要外部预打包权重、缓存初态、四套页表、对称根和 peer 偏移 | 需核对真实量化、分片和跨卡地址 |
| 每步 Host | 提供 embedding、token、mask、两类 RoPE，计算入场哈希、拉取 Engram 原始行与 scale，更新长度、槽位及分区。设备重新查表、投影和门控 | 仍有 Host 取行、拷贝和校验同步。辅助张量操作可能启动其他 kernel，必须与主入口分开计数 |
| 固定批推进 | `prepare → launch → finish → advance → launch → finish`。复用页表、权重、记录地址、设备历史和缓存。只有 512 行分区变化时才重传稀疏计划 | 同流、同 64 条会话、同根，位置加一。换批或改页需重新准备。finish 同步检查入场错误和历史，不负责 EP 全组一致性或回滚 |
| 合成与离线 | [合成脚本](../mega/check_backbone.py)有共享测试权重、零历史 KV、固定路由偏置。[主机 ABI](../tests/host/backbone_abi.cpp)截获计算调用。[SIMT 测试](../tests/host/backbone.cpp)执行共享数值代码 | 合成通过不等于 checkpoint 匹配。旧的两层诊断及早期控制流入口不会被 decode40 调用 |
| 自动迭代 | [RSI](../rsi/START.md) 在整组预约时运行合成五次前向，golden 需现场原生快照，服务仍用独立评测器 | 编译、合成、参考、trace、服务证据分别记录 |

`finish` 发现 miss 或历史异常时整组停止使用该步输出，恢复 KV、环、历史和对称根后重放。旧输出指向可复用缓冲，下一步前必须消费或复制。不要让某个 rank 单独跳过 collective。当前没有动态空 rank 准入，mask 只控制 Engram。

## 和 TPOT41、PyPTO 的差异

三条路径的工作量不同。下面的比较基于源码里的调度关系，无同机时延排名。

| 维度 | TPOT41 | PyPTO 与 pypto-lib | Mega 本次修订 |
| --- | --- | --- | --- |
| 目标 | 八卡单流投机，目标验证体固定 6 行，TP8 | 吞吐模型主目标是每请求 4 行、每 rank B8–256、128K、EP64 等效负载。另有 16 槽 × 4 行的 EP8 DSpark 特化 | 每 rank 64 槽 × 1 行、TP1、EP8。单步 512 个当前 token，3072 条路由/层 |
| 跨层控制 | 40 层共用一段循环，预取当前游标，普通与索引 Attention 汇合到同一套 MoE | 以任务、张量读写和显式 deps 表达就绪，SPMD 可要求同步启动。不能仅从 Python 入口数推断硬件 launch 数 | 一次 decode40 启动，循环标量加载每层记录。静态 JSON 描述依赖，由代码里的 stage 和 join 执行。没有通用的 tile 就绪调度器 |
| AIC/AIV 交接 | 在对应通信分支，AIC 预取 Gate 和共享专家权重。40 个 AIV 走 AR 与 MoE 前两段直接交接，另外 24 个走辅助分支 | MegaMoE 分配 Cube GEMM、AIV0 元数据和权重、AIV1 epilogue 和通信。另有部分核组的同步实现，空行仍要满足依赖 | POD 原生 A4 由 Cube 直读低比特权重，AIV0 元数据与第一半激活，AIV1 第二半、Linear2 进度与通信，两侧归约。外围算子目前大多全网格交接 |
| HC 与 Engram | 从消费者需要的时刻反推前段输出布局与预取时机 | 满足 EPLB 等条件走 HC+Gate 或目标 FFN 融合。L1 可以提前产出两次 Engram 投影，L14 等待就绪再注入 | 每层两次 HC，Gate 单独执行。L1、L14 各自做查询和投影，复用同一工作区，Host 准备原始行 |

### 可复查的上游代码

- [TPOT41 主循环](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L837-L895)、[AIC 预取和 AIV 分工](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L1182-L1247)、[最后一段只做 AIV 同步的例子](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/super_target_pair_b.asc#L82-L159)。
- [PyPTO 编译器保留 core_num、同步启动和资源依赖](https://github.com/hw-native-sys/pypto/blob/a097ec701ae76d70725049acc6ced70d993be76e/src/ir/transforms/legalize_spmd_launches_pass.cpp#L384-L400)。模型实现另见 [吞吐口径](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/docs/models/deepseek_v4_1_flash/index.md#L7-L15)、[Engram 存储与 EP8 特化](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/docs/models/deepseek_v4_1_flash/index.md#L212-L244)。
- [HC 与 Gate 的适用条件](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/decode_fwd.py#L104-L242)、[空 rank 依赖及双 Engram](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/decode_fwd.py#L483-L574)、[重选依赖](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/decode_fwd.py#L827-L904)。
- [PyPTO 的 MegaMoE 提交方式](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/mega_moe.py#L328-L340)、[设备角色及部分核同步](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/kernels/megamoe.cpp#L3636-L3767)、[HC 空闲 lane 的参与规则](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/kernels/mhc.cpp#L3848-L3878)。
- Mega 复用的上游版本见 [锁文件](../rsi/upstream.lock.json)。执行 [复现步骤](V8.md) 后，核对生成目录 build/reuse/include 下两个命名空间中的 mega_mhc.hpp，以及 deep_gemm 的 mega_gate.hpp、paged_sparse_mqa_logits.hpp 和 deep_gemm_pod 的 mega_moe.hpp。生成目录不入库。

## 高吞吐分工与实测决策

本次保留同核分时独占。32 组 × 1C2V 是参与范围，不能当作持续在做有效运算的核数。普通路径共有 **319 次显式 join_grid**，由 40×7 个公共阶段、8×4 个索引阶段、2×3 个 Engram 阶段和 1 个收尾组成。21 个纯向量阶段没有对应 AIC 数学任务。每一处 join 还要排空管线并由两侧 AIV 参与同步。319 不含上游内部同步和 EP 等待。主机回放对普通 319、诊断 359 分别断言，诊断每层多一次路由快照交接。两者都禁止拿同步点数量估计节省的微秒。

| 热点 | 本次实现 | 代价和现场判据 |
| --- | --- | --- |
| [Gate](../csrc/target40/hc.hpp) | 384 列从 3×128 改成 6×64，4 个 M 块共 24 个有效 AIC 任务，原为 12。全部 32 组仍参与同步，AIV 各负责一个 token | 增加 X 重读，可能降低小 MAD 效率。比较路由逐项结果、最后一个 FIX 完成时刻和整层时间。实跑了锁定的 C++ Scheduler 在 Host 上的两种映射，64×384 恰覆盖一次 |
| [C1 刷新](../csrc/target40/c2.hpp) | 64×32 的输出按 32×16 分成 4 个独立任务，每个任务仍有两块 MAD，原为 1 个任务 | 增加操作数重复读。L20 的 17 个输出块和 C2 的 33 个输出块仍会有尾波。记录首尾组完成差 |
| [Sparse FIRST/REUSE](../mega/target40/backbone.py) | 旧版所有描述符都选 bit 0，AIV1 不做分数归约。新版用 4 查询块，按 0、2、1、3 交错，单个 MAD 只看一条请求。32 组按有效的 512 行 tile 均分，最后一块补齐，写回用每组局部起点。SF 由 pack_query 直接写行布局，去掉四次转置 VF 和相应排空 | 等长 16K 候选时每组 64 个 tile，两侧各归约 32 次。FIRST 搬运者与归约者交替。长短混批每组 tile 数差至多 1，单组内的 AIV 比例仍可偏。四查询可能重复装 Q，短序列须复测 |
| [Engram](../csrc/target40/backbone.inc) | 每请求每层 6144 次相同模式的哈希探测收敛到 24 次，96 B 本地槽表由 256 个通道共享，保持掩码及缺行行为 | 增加一次组内线程同步。实际收益受缓存、额外同步、分支及投影时长影响 |
| [连续解码](../mega/target40/backbone.py) | 固定批第二步不重扫四组页表，不重建 40×126 个地址，不重打包记录。增加 repack 与 advance 的第二步对照 | 仍需 Host 准入。分开报告 prepare/advance、H2D、主干、finish、生成全链路，不能把准备工作移出计时后声称服务提速 |

### 预约 EP8 后的次序

1. 按 [V8.md](V8.md) 先完成锁文件检查、离线回归、合编和整组回归。看每 rank 资源使用、标量栈、代码段及事件重入。比较两根与 40 根。慢 rank、热点偏斜、连续跨页和同址重放为必测项，独立根对照不能证明双根安全。
2. 采集真实权重和原生前向的每层 Wo、FFN residual、MoE、路由、选择与新写行。先跑 golden 默认配置，再逐项切换下列对照。保持 checkpoint、八个 rank、token、页表和缓存起点一致。脚本会重新合编并落盘日志。每次单独运行，失败时先定位差异，设备状态未知时停止复投。

```bash
export MEGA_CASE_DIR=/absolute/path/to/one-trusted-step
bash scripts/v8.sh golden
MEGA_GATE_N=128 bash scripts/v8.sh golden
MEGA_GAIN_TEAMS=1 bash scripts/v8.sh golden
MEGA_SPARSE=serial bash scripts/v8.sh golden
```

3. 上述命令只检查正确性。吞吐实验关 capture，在相同输入和约束下与部署的最快合格原生链路交错运行 ABBA，报告最慢 rank 整步 P50/P95、端到端有效 token/s/卡、TTFT/TPOT P95、各组 AIC/AIV 忙时、等数与等事件时间、HBM、L2、指令缓存和 EP 尾部。不能把合成前向、单个 QSMLA 的 137.67 µs 或 profiler 中的启动次数当作整模型收益。
4. 若主要损失来自交接，优先把 HC 的 BF16 行发布与 Gate 首块预取连接起来。每个 16 行块维护生产完成和最后读取完成两个条件，核对 HC 的 8 个 K 分区、所有 Gate N 消费者及下一层复用时刻。先保留全组 Gate→POD 边界。只在参与集合和事件守恒明确后缩小同步域，禁止把普通全网格 kernel 任意裁成子网格。
5. 若 AIV 的 L20 筛选占主导，首先在同一次 score tile 内同时归并 Top512 和八行最大值，保留独立精确 tie-break、跨组边界和尾块参考。128K 的 B64 全量 BF16 分数平面是 16 MiB，节省的实际 HBM 流量取决于缓存命中。若 Host 或 Engram 是瓶颈，试固定分片的原始行窗口、双缓冲与提前计算 L14 投影。后者需要独立的输出空间，不能覆盖 L1 或复用同一核的在途工作。
