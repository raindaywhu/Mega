# MegaKernel 设备实现设计 · 950DT / DeepSeek V4.1-Flash

[最新算子复用与上板说明](UPSTREAM_REUSE.md)给出可运行的层表、量化、对照测试与后端选择。设备层表参考 [build_layer_plan](../mega/v41.py)。KV 源与索引源分开编码，步次、请求代次、页版本与选择版号共同约束槽位复用。新布局的页长及字节 pitch 分开传递。R28 历史数据只适用于当时的实现。

本轮[复核](MEGAKERNEL_REVIEW.md)更新了执行与验证顺序。原设计基于 [Mega df8daa1](https://github.com/raindaywhu/Mega/tree/df8daa14bd6a49fc23b5140685f36d9c6e0b4726) 的设备实现方案。控制器自动将此文档和[路由回放工具](../tools/mega_route_replay.py)提供给开发、测试和复核会话。R28 公共设备函数已提取，完整目标入口与板上验证仍待完成。

## 1. 第一版的执行边界

以普通 Decode、每卡 64 个活跃请求、每请求一行、Attention DP8/TP1、MoE EP8 为设计点。整组 512 个请求，另测全局 64 请求的不同负载。预先核对权重、Engram、KV 和通信窗口的实际容量。若目标长度与批量放不下，记录容量和实际测试点，不可缩短上下文后沿用原口径。按部署确定通信域、专家物理布局、权重与激活精度。核对 [vLLM-Ascend 的模型部署指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)，路由专家的 A4W4 不应外推给所有计算。先关闭 DSpark 建立逐步数值参考，随后匹配基线的投机配置和真实接受率。

每个 rank 每次目标模型前向一次混合设备启动。设备端执行 40 层全部数学和所需通信。主机可在启动前准备请求、页表和通信窗口，层间不得发射额外算子。真实稳态另记输入准备、Engram 数据获取、embedding、LM Head、采样、草稿、校验、提交与回滚的启动数和时间。普通生成步继续向单入口收敛，多入口结果不得标为整步单核。

## 2. 从现有代码提取设备函数

| 当前实现 | 要做的改造 |
| --- | --- |
| [Mega paged.hpp](https://github.com/raindaywhu/Mega/blob/df8daa14bd6a49fc23b5140685f36d9c6e0b4726/csrc/paged.hpp#L700-L846) | 已抽出单个 team 的 [paged_team_body](../csrc/paged.hpp#L717-L841)。保留现有 paged 外壳作回归，asc_init 仅由全局入口调用。保留槽位释放与 1C2V 交接，禁止将 team_boundary 当跨 block 屏障 |
| [Mega packed_decode.py](https://github.com/raindaywhu/Mega/blob/df8daa14bd6a49fc23b5140685f36d9c6e0b4726/mega/packed_decode.py#L64-L76) | 将逻辑索引转物理槽位、有效长度、空槽屏蔽、输出转换移入设备。保留 128 窗口、最多 512 压缩行及已有成对 tile 布局。SWA 路径跳过压缩区。复用压缩选择之前核对页表和代次 |
| [TPOT41 主干](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L837-L895)与[外壳](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/super_target_pair_b.asc#L82-L137) | 学习常驻混合入口、LayerMeta、层间指针推进和尾部衔接。原代码的 6 行、TP8 归约不能直接作为 B64 的 EP 调度 |
| [PyPTO 层循环](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/kernels/mega_reuse_layer_tp8.cpp#L65-L140) | 参考各角色的最后读写点和 LayerDone。其 count 是当前层组长度，不能据此认定 40 层一次启动 |
| [PyPTO 常规前向](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/decode_fwd.py#L159-L270)与[MegaMoE](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/kernels/megamoe.cpp#L3666-L3755) | 优先研究该路径的 mHC、路由、输入窗口、专家计算和归并。提取角色切换和工作区机制，核对编译宏、核数、精度与实现许可 |

拟在 csrc/target40.asc 保留唯一生产编译单元，csrc/target40/ 下按 abi、sync、hc、attention、moe、ep 分头文件。mega/target40/ 负责离线生成、绑定和回放。首关按 [L2→L3 协议](../rsi/l2_l3.md)提供生产端与消费端调试观察点。调试 ABI 与产品入口共用相同设备函数。目标入口只包含 [attention_device.hpp](../csrc/attention_device.hpp)，不能包含 dual_bank.asc。R28 独立编译入口继续做回归。

## 3. 固定数据契约

| 对象 | 生命周期与字段 |
| --- | --- |
| LayerDesc[40] | 初始化一次。层型、压缩比、压缩 KV 源层、候选池源层、TopK 源层、Engram 标志、权重和 scale 地址、布局、量化、通信域和计划编号 |
| StepDesc | 每步填一次。step_id、请求槽、位置、有效行、请求代次、页表地址与版本、滑窗写位置、投机映射。活跃行与物理容量分开 |
| LayerState | 当前与下一代残差和 HC 系数，按最后消费者决定双缓冲能否复用。每层独立滑窗。压缩数据按源层和请求保存。TopK、候选池与压缩 KV 各有独立生命周期 |
| PhasePlan | 各阶段可用的 block、角色、tile 顺序、读写缓冲、事件和发布条件。编译期生成几套固定计划，运行时用真实行数和专家计数绑定任务 |
| EPWindow | source rank、destination rank、expert、source row、topk slot、权重、计数、数据区、ready 与 consumed 代次。容量按允许的最坏路由或可回压分块设计 |
| DebugTrace | 预分配每 rank/层/阶段的计数、第一处错误、收发和等待。独立 profiler 验证真实 launch，计数不能替代 profiler。性能版本关闭调试写回 |

[模型配置](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/config.py#L185-L239)给出 4 条 HC 通道、5120 隐藏维。仅一个 B64 × 4 × 5120 的 BF16 状态已占 2.5 MiB。按 tile 保留局部状态，用 GM 保存跨 block 或长生命周期数据。相同物理地址在请求换代、页表替换、投机回滚后不能继续套用旧描述。

| 层 | 压缩和索引动作 |
| --- | --- |
| 0、1 | SWA。L1 含 Engram |
| 2–7、8–13、14–19 | 组首生产 C2 压缩状态及索引，组内复用。L14 含 Engram。更新按各请求位置判断压缩边界 |
| 20–23 | L20 生产 C1 状态、候选块池和本组 TopK |
| 24–27、28–31、32–35、36–39 | 每组首层使用 L20 对应的键和候选池重新打分。组内复用最新 TopK，禁止用 L20 的最终 TopK 贯穿后 20 层 |

同组仍需每层独立读取权重、更新本层窗口、做输出投影和完整 MoE。检查部署中的候选筛选开关与实际长度，不能无条件截断有效集合。

## 4. 设备主循环

下面是顺序和依赖伪代码，接口不是可直接调用的 CANN API。一个混合入口内使用编译期角色分派，层循环禁止整体展开 40 次。

```cpp
asc_init();
for (int l = 0; l < 40; ++l) {
    auto d = layer_table[l];
    auto e = make_epoch(step, l);
    hc_engram_norm_qkv<Role>(d, state, batch, e);
    window_and_optional_index<Role>(d, batch, e);
    publish_and_wait_for_required_kv<Role>(d, e);
    for (int team = block_idx; team < live_teams; team += block_num)
        attention_for_team<Role>(d, batch, team, e); // 调用 paged_team_body<Plan, Rows, Packed>
    retire_local_attention_and_publish<Role>(e);
    out_projection_hc_gate<Role>(d, state, e);
    seal_routes_and_dispatch<Role>(d, batch, e);
    shared_and_routed_expert_tiles<Role>(d, e);
    combine_and_finish_hc<Role>(d, state, e);
    publish_and_acquire_layer_state<Role>(state, e);
    advance_state_views(state);
}
```

用[静态依赖检查](../rsi/mpmd.py)核对物理核和缓冲复用的显式前驱，格式见[复核文档](MEGAKERNEL_REVIEW.md)。第一版允许跨 block 依赖处采用保守的全体交接，测清楚后去除不必要的屏障。每个依赖都必须标明生产者集合、消费者集合、可见范围、事件代次和最后使用点。核数按实测可同时常驻的 block 上限确定。若有未驻留的 block，忙等全网格可能死锁。用实际平台支持的同步与可见性原语。没有任务的参与者也必须走协议。禁止在迭代次数不一致的 team 循环中等待所有 block。

示例用 32 个可常驻 block、64 个 H64 team。block b 依次处理 b 和 b+32。B63 时部分 block 少一轮，跨 block 交接放到所有本地波次退出之后。若前一波完成就开始投影，必须用对应行和输出分片的 ready 条件替代全体交接。

| 阶段 | AIC | AIV0 | AIV1 |
| --- | --- | --- | --- |
| 进入层 | Q、KV 等矩阵投影 | HC、归一化 | 输入准备、RoPE 与写窗 |
| 稀疏索引 | Index 打分，随后切 QK | 分块 TopK 和归并 | 压缩、页表和映射 |
| R28 内层 | 顺序发射 QK、PV | 在线 softmax、归一和累加 | 两路页搬运、解包和供数 |
| Attention 转 MoE | 输出投影，随后 Gate 投影 | 后处理、HC、RMSNorm | 量化与窗口写入，随后路由整理 |
| MoE | 共享和路由专家 W13/W2 分时 | 路由元数据、权重处理、归并分片 | 数据收发、激活、回传分时 |
| 层间 | 上一份权重最后读取后试预取 | 收齐结果、HC 更新 | 退休窗口和发布状态 |

表中给出首版角色归属。每一格内按前驱顺序串行。跨角色重叠必须有明确的不同数据片、独立缓冲和事件。R28 的事件和 EP 事件应建立一份统一资源表，跨阶段只有在两端都退休后才能重新分配。同一 AIV 不同时做两项向量计算。未验证带宽前，默认不开跨层预取。

## 5. 高吞吐调度的核心选择

Attention 按请求波次做，路由元数据和输入可以提前到达。第一版将一个专家在本层的全部请求合并，专家权重按 N、K 分片复用。先按所有来源的 count 和前缀确定每个专家的输入范围，然后按就绪的专家块推进 W13 → 激活和量化 → W2 → 回传。首版固定专家/分片顺序。后续仅在计数已封口、数据可见时提前消费对应专家组。其他专家尚未收齐时可推进共享专家或独立数据搬运。不同卡无须在每个专家上全局栅栏。

每个源 token 最终收到 6 个带路由槽位的贡献和共享专家结果。按参考实现的位置和精度施加权重，固定归并次序，检查重复、遗漏和上一代回包。零请求 rank 也可能拥有远端请求要使用的专家，必须参与收发。每个源头显式发布零计数。消费者确认最后读取完成前，生产者不能复用对应环槽。收发协议需保证通信角色在本地专家未启动时也能推进，防止所有角色阻塞在等包状态。

按每卡 64 个普通 Decode 行、8 卡、384 个路由专家、每行选 6 个、每卡 48 个不复制专家计算。每层全局 3072 项分派，平均每个专家 8 行。每个 W4 专家三块裸权重合计 3 × 5120 × 2304 ÷ 2 = 17,694,720 字节。若同一专家在每个非空微批中读一次权重，微批间没有缓存复用，独立均匀选路下切成 g 个等大微批的每卡期望访问量为

```text
48 × g × [1 − (1 − 6/384)^(512/g)] × 17,694,720 bytes
```

配套脚本用 40 组独立随机路由记录作示范，seed=41。表格中的 MB 按十进制计算，未计 scale、共享专家、填充、重复读取与缓存影响。

| 每卡分组 | 专家访问次数相对整批 | 每卡每层权重需求 MB | 每次访问平均行数 |
| --- | ---: | ---: | ---: |
| 1 × 64 | 1.000 | 849.2 | 8.00 |
| 2 × 32 | 1.964 | 1667.8 | 4.07 |
| 4 × 16 | 3.462 | 2939.7 | 2.31 |

该估计只描述将每一波独立跑完专家计算的代价。分波发送但在目的端合并同一专家，依然属于整批复用。若 B64 指全局 64 个请求，每卡只有 8 行，均匀路由的均值降到 1 行/专家，不能沿用上表。DSpark 下以实际参与验证的行数重算。

### 用真实路由复核

在安全环境中从同一层同一步汇总各源 rank 的物理专家 ID，保留实际调度顺序并剔除 padding。每行 JSON 对应全卡的一步一层，routes 形状为 8 个 rank × 各自活跃行 × 6。每 rank 的物理专家编号连续 48 个，若部署不同需先重映射。副本、动态迁移和异步时间窗口另建模型。禁止把用户请求和原始权重放入回放文件。

```bash
python3 tools/mega_route_replay.py --batch 64 --samples 40 --waves 1 2 4 --tile-m 16
python3 tools/mega_route_replay.py --input routes.jsonl --waves 1 2 4 --tile-m 16 --detail
```

新增两列分别估计按专家跨波累计后的 M 分块次数相对整批的比值，以及末个非空波次前凑满整块的分派占比。尾块等所有来源封口。先评估分波早发和整批合并，再根据真实热点做整块早算。记录每卡权重需求、每个专家的实际行数、最重 rank 的分派数和每层峰值。脚本的分波按各源 rank 的调度顺序近似等分。出现不等长批次时核对切分边界是否符合真实实现。最终以硬件 HBM 读量、L2 命中、AIC 工作时间、通信等待和全步吞吐判定。估算值不能替代实测。

## 6. 交给研发 Agent 的验收顺序

1. 直接在两层真实设备入口中建立 LayerDesc、StepDesc、状态双缓冲和跨 block 发布协议。输入来自参考前缀。L2 完成 C2 压缩、TopK、Attention、真实专家和 HC 状态更新，L3 使用这些结果及自己的滑窗和权重。按 l2_l3_kv → l2_l3_attn → l2_l3 三次保留可回归实现。第三次必须取消注入的 L3 输入，闭合整个依赖。
2. 按[固定检查器](../rsi/l2_l3.py)对照独立 CPU 参考，覆盖原地址基准、改变 L2 输入或历史、恢复基准、空压缩只用窗口。分别从真实生产端和读端取数，验证旧代状态、压缩 KV、索引和滑窗串用能被检出。追加跨 block 的环形依赖反例，比如下一层每个 block 必读相邻 block 在上一层写的指定行。覆盖 B1/17/63/64、空块和换代。单卡回放只验开发逻辑。
3. 沿[默认任务](../rsi/mission.json)补齐 L0–3、L13–15、L19–25、L37–39，接上分布式 EP 和完整 L0–39，覆盖 Engram、压缩比变化、重选与投机状态。验证连续 Decode 步、换请求、零接收、迟到和窗口复用。把错误定位到首个层、rank、阶段和 token。
4. 将相同设备函数组织成分段对照版本和单次启动版本。固定精度、输入、卡数、并行、编译选项和服务配置，分别测单次启动本身、设备内中间结果传递和分组流水的增量。检查热路径指令体积、取指等待和最慢 rank。若单核更慢，先处理代码布局、同步或权重重读。
5. 用真实权重和逐 rank profiler 验证一次前向单入口 L0–39，多步数值、路由和缓存一致后接普通整步、DSpark 与服务。按相同质量和 TTFT/TPOT P95 约束，比较原生 vLLM-Ascend 和候选的稳态最终提交输出 token/s/卡。证据格式遵守 Mega 的 rsi/SERVICE.md。
