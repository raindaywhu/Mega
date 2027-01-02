# Mega 工作计划 · 40 层主干在一次设备启动中执行

**目标**　在昇腾 950DT 上为 DeepSeek V4.1-Flash 实现高吞吐 Decode。每个 rank 在一次目标模型前向中只启动一个常驻混合 Kernel。该程序在设备端推进 L0–L39，覆盖各层状态混合、Attention、MoE 路由与专家计算、所需通信和层间状态交接。中途不返回主机发射下一层。按相同模型质量、TTFT 与 TPOT 约束下的有效输出 token/s/卡验收。

**当前状态**　[v12](V12.md) 已提供 40 层单启动主干候选。先合编 csrc/backbone40.asc，在预约 EP8 上验证共享双根、40 层路由和 L0 到末层的扰动传播。再用真实 checkpoint 的逐层输出定位偏差，保留 [v7 双层](V7.md) 和 [v6 诊断](L23_DEVICE.md) 做回归。当前仅通过离线检查。每 rank 实际发射数、模型精度与整机收益仍待真机证据。

**既有对照**　R28 实现了已选稀疏 KV 的量化 Attention 核心。[独立入口](../csrc/dual_bank.asc) 遍历查询和头组，调用已提取的 [paged_team_body](../csrc/paged.hpp)，参数中没有模型层表。量化启动器的重复发射用于测量。两个循环均不能执行 40 层主干。仓库还没有包含 Attention 和 MoE 的完整主干层在同一次设备启动中跑通。[R28 测试](R28_TO_LAYER.md)继续作为子模块回归，单层耗时或领先原生 QSMLA 都不作为启动全层开发的前提。

**验收分两层。** 首先验收 40 层目标主干一次启动。完整生成步另报 embedding、LM Head、采样、草稿、校验、提交与回滚的实际启动数。普通 Decode 继续把首尾收进同一入口。启用 DSpark 时，若草稿单独启动，只能标为主干单核，不能把整步标为单核。若要验收包含投机的完整一步，需将草稿、校验、状态提交及回滚也接入同一设备入口。

## v12 优先实验

首批实验使用 [总控说明](../rsi/START.md) 与独立状态目录 rsi/run-backbone-v12。按 [v12 设计与验证](V12.md) 检查 [14 档脚本](../scripts/v12.sh)。先做正确性，再按整步筛选，最后按有效提交吞吐验收。

1. 先合编默认 pipe，并与同源 base 核对 8 个 rank 的实编配置、两次重入、扰动、恢复、257 页尾块与生产权重逐层输出。真实数据、EP8 和每 rank 启动 trace 缺一项都要注明。
2. Wo 在 base、merged、range 间比较。检查两个本地信用、首块直送、环形 K 顺序和 1/2/4/8/16 覆盖。QA 检查 stripe、compact 的 M16 分片、MX 与首块提前量。评估 GM 发布、重试、PIPE_ALL、首个慢组的实际阻塞。
3. Flash→Wv 对照 base、lead2、lead4，查前 32 行能提前执行多少 MAD、AIV 写第五槽的反压、片上装入量和 GM 单遍读取。用 direct 对照 both 判断保留 M64 的价值。单核分时独占。
4. 单独验证 fine 对 fine0。控制器以外的独占时段运行 screen 或单组 ABBA，按每步最慢 rank P50/P95 筛选。通过真实模型和服务合同后，比较同栈最快原生、相同设备函数分层发射与 40 层单启动。

## v11 历史对照

固定每卡 B64、DP8/TP1/EP8。[十一档脚本](../scripts/v11.sh)和[逐项依赖](V11.md)共用主干入口。总控以 balanced 为编译和合成回归候选，单独留出设备时段跑全矩阵。真实模型保持逐算子精度，路由专家 W4A4。

1. 先合编 balanced 和 v10 lean，两者使用相同外层调度。过八卡五项重入、257 页尾块与真实权重逐层检查。首次差异按 HC 的统计与 Prenorm、QA 的两段尺度、Wv 的半块累加、O 与残差顺序定位。
2. 先测 balanced 对 lean，再测 dma 对 lean、wv 对 dma、balanced 对 merged。核实权重请求、L0B 和 MX 容量、首条 MAD 提前量和最慢 rank 整步开销。若两块 M32 增加的指令抵消了首块提前量，保留单遍 M64 对照。
3. 单测 hc、rows、qkv、split，最后测 fine。统计被合并的早启动机会、组 0 尾部、GM 票据和失败重试。以逐步最慢 rank 的 ABBA 分布筛选候选，进入多步真实请求和服务对照。保持 AIC、AIV 各自计算分时独占。
4. 仅续跑旧版实验时使用原工作树和 rsi/run-backbone-v11。按[总控说明](../rsi/START.md)保留每轮构建、回退和独立复测证据。只有在质量、TTFT、TPOT P95 合格后，才按有效提交 token/s/卡判胜。

## v10 历史对照

先用 [十档脚本](V10.md) 复核 v9 基线，逐项核对 Q 两半头、Flash 的 16 行尺度发布、Wv M32、Wo 输出分区和 HC 输入分片。保留 v8 的 319 处全网格基线与 [v9 七档实验](V9.md) 定位旧问题。总控检查八份实编配置及逐层参考，先修首次失败再推进。full 的 69 处外层 AIV 之外，Q 波次和其他内部集合必须计入。不得按集合次数判胜。

优先把 full 和 lean 分别与 v9 同输入 ABBA，再对照 wide、single、out 隔离额外权重读取、两波等待与 43680 次输入票据读取。逐 rank 采集实际时间线，注明 M32 是否真的早读。合成只作筛选。用真实服务验证等质量、等时延约束下的有效吞吐，确保每个物理核计算分时独占。

## 本轮顺序和交接

先按[上游复用协议](UPSTREAM_REUSE.md)固定数据与测试，再用 [PackedDecode](../mega/packed_decode.py) 对比页内紧排、页间有填充和选择复用。主机可验证层表、shifted HC、Gate、两种 KV 编码和路由分布。设备仍需核查真实命中、访存正确性、等待与指令开销。

1. 首个补丁在 L2 生成长路物理槽位，L3 读取，窗口保持独立。扰动任意一项依赖后验证旧结果失效。两种格式分别回归，记录每层映射次数、实际搬运和尾波时间。
2. 保留同一入口，接入投影与真实 Attention，再以 shifted HC、专家计算闭合 L2→L3。先对齐逐算子舍入点，再逐项试 QKV 合投影、输出布局直连与复用驻留缓冲。用分段版和全融合版定位收益。
3. 逐层组扩到 L0–39，重点复测 L14 和 L24 两种切换。EP8 先收齐整批作为正确性基线，再试早发与目的端满块先行。以最慢 rank 结束时间和最终提交吞吐决定策略。
4. [独立服务评测](../rsi/SERVICE.md)先筛合格原生实现并冻结，再逐次 ABBA 复测。记录无法使用的分支及原因。按[新版任务提示](../rsi/START.md)在新目录继续，不覆盖旧证据。

## 1. 参考实现的实际边界

TPOT41 最早引用的 [ee1145e](https://github.com/yanghaomai/tpot41/blob/ee1145ea38cc7a99c7448c537344df2ae72f7986/csrc/fused_target_40l.asc#L854-L895) 已含主干层循环。复核版本为 cb359e1。PyPTO 模型实现固定到 pypto-lib 788c67b。以下都是源码事实，现场是否命中相应路径需查运行配置和设备 trace。

| 实现位置 | 执行方式 | Mega 要保留的机制 |
| --- | --- | --- |
| [TPOT41 图入口](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/engine/backbone.py#L1231-L1257)与[目标核调用](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/engine/backbone.py#L1329-L1356) | 在[满足开关与格式条件](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/engine/backbone.py#L1099-L1126)时，A 跑三层 DSpark 和 Pair A，B 跑 40 层主干和 Pair B。还保留其他路径 | 分别计数图回放、设备 launch、层数。一次图回放不等于一个设备 Kernel |
| [Host 打包](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/engine/ops_fused.py#L1231-L1317)与[LayerMeta](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L34-L54) | Host 初始化时准备每层 64 B 元数据，每项指向更大的描述表，权重和工作区按地址绑定。40 项共 2560 B，仅为一级索引大小 | 静态层表与动态批次表分开。残差、KV、索引、权重与通信窗口的所有者显式标出 |
| [SuperKernel B](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/super_target_pair_b.asc#L82-L159) | 一个 1C2V 混合入口，生产分支发射 32 个 block。设备函数运行 40 层，接着进入校验与下一轮种子处理 | 将算子数学与现有启动外壳分离。主干调用设备函数，禁止循环调用 Python、ctypes 或独立 ACL 启动器 |
| [层循环](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L854-L895)、[Normal 与 Indexed](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L988-L1027) | 入口读 cursor，按层表选择普通或索引分支。公共阶段只保留一份设备代码 | 用固定层型与循环复用热路径，避免把 40 份完整设备程序展开。罕见代码分开布局，跟踪指令缓存 |
| [Attention 末端到 MoE](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L1180-L1248) | AIC 预取 Gate 与共享专家权重。带通信的路径中 40 个 AIV 处理归约与 MoE 前处理，其余 AIV 分担辅助任务 | 同一物理资源分时复用。分工按阶段变化，不能把某个 AIV 永久限定为取 KV |
| [MoE 及层间状态](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L1285-L1315) | 经过共享和路由专家路径，推进 cur_h、cur_pre、cur_x、cur_post、cur_comb，接入下一层。部分数据通过 GM 指针传递 | 一次启动允许分阶段读写 GM。不得假设全模型中间状态全驻 UB 或寄存器 |
| [通信窗口](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/engine/comm.py#L84-L160)及[末层交接](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/super_target_pair_b.asc#L112-L132) | Host 初始化多卡通信域和窗口，设备端计算与通信交接。末层按 AIC/AIV 使用不同等待点，并预取冷代码 | 统计独立通信 launch，验证同步代次、内存可见性和尾部释放，区分通信初始化与稳态执行 |
| [PyPTO 模型层组](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/target_layers.py#L328-L355)及[设备循环](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/kernels/mega_reuse_layer_tp8.cpp#L65-L129) | 特定 TP8 路径通过 count 驱动层组循环，Cube 与 Vector 各执行本角色程序，进入 run_moe，再用 LayerDone 交接 | 借鉴分组内状态复用、最后读写点和分角色释放。该实现的[六层组](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/target_layers.py#L818-L831)与[四层和末段小组](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/target_layers.py#L1157-L1173)不能当成 40 层一次发射的证据 |

TPOT41 为单流 TP8 组织，主干[计算行数固定为 6](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L837-L845)。Mega 的 B64 是独立请求，MoE 路由、权重排布、通信量和卡间负载均可能不同。保留全层执行结构，重新量取高吞吐分工。若选择 Attention DP 与 MoE EP，要在设备内完成 dispatch、combine 和路由不均时的流控。TP8 的 AllReduce 不能直接替代 EP 的通信语义。

## 2. 全层原型应交付什么

层号从 0 开始。下表来自[模型配置](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/config.py#L185-L229)和[源层选择逻辑](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/config.py#L109-L140)。启动前按实际 checkpoint 校验。正常路径共 32 层，包含两层纯窗口及 30 层复用。索引路径共 8 层，其中 4 层生产压缩 KV，另 4 层重选索引。

| 层号 | 压缩 KV 与索引依赖 | 必验状态 |
| --- | --- | --- |
| L0、L1 | 纯滑窗 | 起始状态，L1 的 Engram |
| L2–7、L8–13、L14–19 | 每组六层，首层产生 C2 压缩 KV 和索引，后五层复用 | L14 同时含 Engram。逐层独立维护窗口，不能把共享压缩数据误用于窗口 |
| L20–23 | L20 产生 C1 压缩 KV 和索引 | 从 C2 切换到 C1，检查候选集合和有效长度 |
| L24–27、L28–31、L32–35、L36–39 | 每组首层重选索引，继续使用 L20 的压缩 KV | 四次重新选索引不能触发四次重建 KV。启用 DSpark 时校验 L37–39 所需状态 |

每一层都经过本层真实的投影、注意力、状态混合、路由、共享及路由专家与所需通信。索引复用只省去被复用的计算。量化逐算子跟随相同社区后端，不能把所有张量改成 W4A4。

### 设备组织

1. **静态层表**记录层号、层型、KV 生产层、索引生产层、权重和 scale 地址、各分支所需状态、通信方案与工作区最大活跃区间。**动态批次表**记录真实请求、位置、页表、有效行、路由计数及通信代次。静态分工允许每步数据变化。
2. **单一设备入口**在每个常驻 block 外层按照同一层序推进。在每一层内部，按阶段把物理核映射到 projection、Attention、MoE 和通信任务。R28 的 team 循环只能作为其中一个阶段。让一个 team 独自跑完 40 层后再处理下一条请求会破坏跨请求 MoE 聚合和全卡同步。
3. **交接条件**区分同一 1C2V 内的事件、卡内跨 block 可见性以及跨 rank 收发完成。空专家、空请求、尾波和零接收的 rank 都必须遵守约定的发布与等待次数。不能让未常驻的 block 承担解除屏障的责任。层间状态按最后消费者完成点复用，通信与工作区使用代次防止读旧数据。
4. **独占与分时**要求同一个 AIC 的 QK、PV、投影和专家 GEMM 有明确先后，同一个 AIV 的解包、归并、选索引和路由也有先后。可提前搬下一层与上层结果无关的权重，不能提前消费下一层的输入。不同硬件单元允许重叠，前提是缓冲、端口与带宽冲突已验证。
5. **一次启动的证据**包括按 rank 的设备 trace、L0–L39 的执行顺序与计数、跨层状态和最终数值。另列独立启动、图外操作和回退。若仍有逐层 host launch、独立通信算子或占位专家，记录为未完成。

## 3. 先跑整个主干，再按首个差异定位

v12 预检及 develop 的每个候选先合编全量入口。确认独占逻辑卡 0–7 时传入 --reserved-ep8，控制器会先检查每个 rank 的全层合成冒烟结果，再执行下表的分段回归。单卡只编译 EP8 入口和运行本卡诊断。独立的 scripts/v12.sh golden 用于现场参考对齐。表中的阶段顺序用于防止回退，不要求从零重写主干。

以[设备设计](MegaKernel_B64_EP8.md)和[机器可执行的默认任务](../rsi/mission.json)为准。控制流、单独 RMSNorm 和 R28 可按需诊断，均不作为起跑条件。每次启动先核对状态中的 next_gate。新任务目录第一关应显示 l2_l3_kv。设计修订与消融顺序见[实践复核](MEGAKERNEL_REVIEW.md)。

| 顺序 | 实施 | 验收证据 |
| --- | --- | --- |
| 1 · l2_l3_kv | 参考投影输入，真实 C2、索引、TopK、写窗与 L3 消费 | 选中行、读写端索引、独立窗口、空压缩和换种子复测 |
| 2 · l2_l3_attn | 接入两层投影、RoPE、真实 Attention 与输出投影。可注入进入 L3 的参考 HC | 先前依赖仍生效，改变 L2 后 L3 的 Attention 必须响应 |
| 3 · l2_l3 | 闭合 L2 Full → L3 Reuse，取消 L3 输入注入。两层都包含真实投影、HC、Attention、路由、共享和路由专家。压缩数据与 TopK 在 L2 生产，L3 消费并更新自己的窗口 | [首关检查](../rsi/l2_l3.md)对比两层观察点，验证旧状态、旧 KV、旧 TopK、错误滑窗及输入恢复 |
| 4–7 · 层切片 | L0–3，L13–15，L19–25，L37–39。每个切片以前缀参考初始化，不能在切片内部注入下一层输入 | 覆盖两个 Engram、压缩来源切换、重选、尾层与投机状态，复跑此前切片 |
| 8 · exchange40 | 同一入口内做 EP dispatch、共享与路由专家、combine。Attention 分波，目的端按专家整批聚合 | 覆盖偏斜、零请求、跨 rank 收发和窗口回压。单卡回放只算开发证据 |
| 9 · backbone40 | 使用 v12 执行完整 L0–39，层间无 Host 发射 | 多步核对 HC、KV、TopK、专家分配和输出，真实验收须逐 rank 给出 trace |
| 10–11 · generation、service | 接入首尾和采样，核对 DSpark 接受与回滚，部署真实权重和服务 | 对照相同模型、精度、输入和随机状态。单列主干、普通整步、投机整步的启动数 |
| 12 · throughput | 每卡 B64、DP8/TP1/EP8 为主点，覆盖 B16/32/64/96/128 与长短混合。按最慢 rank 的热点做消融 | 按相同质量及 TTFT、TPOT P95 约束，比较稳态有效提交输出 token/s/卡 |

### 自主迭代与交接

按[本地 Agent 交接指令](../rsi/START.md)运行。每次附基线 SHA、候选摘要、最后通过的阶段、下一关、真实层覆盖、首个错误和恢复命令。开发阶段用独立测试和只读复核逐步扩展。逻辑 rank 回放、单卡测试、合成权重都只能作为开发证据。通过 service 仅说明对照接口已开发，[服务评测器](../rsi/SERVICE.md)负责真实验收。

保留三种执行方式。原生 vLLM-Ascend 作首个基线，同一批设备函数的分段启动版用于归因，常驻全层版用于正式挑战。首次满足全部正确性和服务约束后，记录实测起点。下一版先挑战当前最佳候选，再独立复测原生。只有显著领先原生才能标记 verified_service。回退时保留上版。未给绝对目标时按预算分批继续搜索。按[运行说明](../rsi/README.md)恢复，同一状态不能更改基线与已锁定的评测口径。切片通过、全层控制流、预算耗尽和设备不可用都不算最终目标达成。
