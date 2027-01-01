# Mega 工作计划 · 40 层主干在一次设备启动中执行

**目标**　在昇腾 950DT 上为 DeepSeek V4.1-Flash 实现高吞吐 Decode。每个 rank 在一次目标模型前向中只启动一个常驻混合 Kernel。该程序在设备端推进 L0–L39，覆盖各层状态混合、Attention、MoE 路由与专家计算、所需通信和层间状态交接。中途不返回主机发射下一层。按相同模型质量、TTFT 与 TPOT 约束下的有效输出 token/s/卡验收。

**当前状态**　R28 实现了已选稀疏 KV 的量化 Attention 核心。[设备入口](../csrc/paged.hpp#L717-L840) 中的 team 循环遍历查询和头组，参数中没有模型层表。[量化启动器](../csrc/dual_bank.asc#L331) 的重复发射用于测量。两个循环均不能执行 40 层主干。仓库还没有包含 Attention 和 MoE 的完整主干层在同一次设备启动中跑通。[R28 测试](R28_TO_LAYER.md)继续作为子模块回归，单层耗时或领先原生 QSMLA 都不作为启动全层开发的前提。

**验收分两层。** 首先验收 40 层目标主干一次启动。完整生成步另报 embedding、LM Head、采样、草稿、校验、提交与回滚的实际启动数。普通 Decode 继续把首尾收进同一入口。启用 DSpark 时，若草稿单独启动，只能标为主干单核，不能把整步标为单核。若要验收包含投机的完整一步，需将草稿、校验、状态提交及回滚也接入同一设备入口。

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

## 3. 执行顺序和退出条件

| 顺序 | 实施 | 验收证据 |
| --- | --- | --- |
| P0 全层控制流 | 先做层表、状态 ABI 和一个 40 层常驻入口。用可辨认的逐层输入输出和校验值验证每层都依赖上一层，覆盖 B64、多波、空工作与跨核交接 | 每 rank 一个目标入口，40 个层号各推进一次，无事件泄漏。使用代理计算的结果只验控制流，不报模型性能 |
| P1 全层数值 | 在同一入口内依次接入真实设备函数，先验证 L0–3 的窗口、Engram、索引生成、复用和 MoE，再验证 L19–24 的压缩切换与重选，最终覆盖全部 40 层 | 中间切片只用于调试。连续多个 Decode 步核对各层输出、HC 状态、KV 写入、TopK、专家分配、通信和最终 logits，任何占位阶段未移除都不能通过 |
| P2 完整生成步 | 按部署接入首尾和采样。启用投机时同时验证草稿、校验、接受及回滚，明确整个 step 的实际入口数 | 对照相同 checkpoint、请求、量化和随机状态，核对输出、接受率、位置推进和缓存一致性 |
| P3 高吞吐优化 | 按全步 trace 决定先改跨层预取、MoE 负载均衡、核间等待、布局或指令缓存，逐项消融 | B16/32/64/96/128，真实长上下文和长度混合。固定卡数与并行、服务约束和基线，报告稳态有效输出 token/s/卡及 TTFT、TPOT 分位数 |

### 下一轮交接

使用[默认 RSI 任务](../rsi/mission.json)推进。先核对 P0 的层表、设备入口、主机状态参考和测试，fresh40 通过后自动进入 norm40，沿同一主干接入 P1、P2、P3。输出目标 trace 时单列每个 rank 的启动数、真实层覆盖、占位层及回退原因。同步记录实验 SHA、板型、软件栈、模型、精度、并行方式、批量与形状、失败层、状态差异和下一个阻塞点。性能测试关掉调试写回。旧 QSMLA、完整 Attention 和标准框架只作数值与性能对照，不再作为开发阶段的终点。

### 自主迭代验收

总控按[交接指令](../rsi/START.md)运行。每次交接附基线 SHA、候选摘要、最后通过的阶段、下一关、失败反例和恢复命令。开发阶段先用固定的 RMSNorm 数值参考，再用独立测试和复核逐步扩展。逻辑 rank 回放、单卡测试、合成权重都只能作为开发证据。通过 service 仅说明对照接口已开发，独立[服务评测器](../rsi/SERVICE.md)负责真实验收。

首次评测用 vLLM-Ascend 作 A，完整候选作 B。显著胜出后再挑战已验证的最佳版本。任何一次退化都保留上版。未给绝对目标时按预算分批继续搜索。按[运行说明](../rsi/README.md)恢复，同一状态不能更改基线与已锁定的评测口径。控制流通过、预算耗尽和设备不可用都不算目标达成。
