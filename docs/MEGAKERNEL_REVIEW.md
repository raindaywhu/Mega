# MegaKernel 设计复核与上板实验顺序

2027-01-01 · 复核起点 [Mega 5183411](https://github.com/raindaywhu/Mega/tree/518341147b9241cbe630e1d58aa2e16aa4c66621) · DeepSeek V4.1-Flash / 950DT

**保留每 rank 一次启动运行 L0–39 的目标。** 第一版离线确定 AIC、AIV 和缓冲区归属，运行中按请求、专家和页表的实际就绪状态放行。一个物理计算单元分时执行自己的工作。首个跨层验证点是 L2 发布的真实 C2 数据能否被 L3 正确消费。吞吐实验先消除额外的权重访问和空等，再尝试提前执行路由专家。

这次已经把 R28 从全局入口中提取出来，增加静态检查、跨层验证与路由回放，修正 RSI 选择候选的方式。仓库还没有可交付的 L2→L3 全计算入口或 40 层权重运行记录。下文将外部实现、合成推算和待验证假设分列。

## 一、公开实践改变了哪些决策

| 证据 | 适用范围与本项目决策 |
| --- | --- |
| [TPOT41 的层循环](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L837-L895)与[层尾状态推进](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L1285-L1315) | 复用设备函数、层描述表与状态指针。保留真实层间依赖，不展开 40 份代码。该路径的小行数和 TP8 归约无法预测每卡 B64、EP8 的负载。 |
| PyPTO 的 [Full](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/decode_c2a_full.py#L624-L812)、[Reuse](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash/decode_c2a_reuse.py#L84-L100) 与 [TP8 层组](https://github.com/hw-native-sys/pypto-lib/blob/788c67bdf4168a18135433a5173871031bc4270f/models/deepseek_v4_1_flash_lowlat/kernels/mega_reuse_layer_tp8.cpp#L65-L140) | 分离压缩 KV 的源层、TopK 的选择层和逐层独立窗口。测试要同时查发布端和消费端。在压缩区为空时也要更新本层窗口。低时延层组循环只证明相应组的边界。 |
| [FlashMLA 的 Ascend 融合路径](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169#fused-norm--rope--attn--rope--cast-kernel)及[部署说明](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html) | 对齐 Q-RoPE、稀疏 Attention、逆向 O-RoPE 和输出 cast 的完整边界。该融合中的 Q-norm 只用于 V4，保留 V4.1 模型自身规定的归一化。逐算子校验 MX 格式、scale、布局和舍入，不能将 routed W4A4 外推到 KV、Attention 和共享专家。上板记录服务真正选中的算子。 |
| [DeepGEMM-Ascend 的 MegaMoE 分发与计数](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/comm/mega_moe.hpp#L108-L202) | 元数据、路由槽位、权重与计数的可见顺序随分支变化。高吞吐先验证元数据就绪、计数发布、对端前缀计算和上一代回收，再接 W13、SwiGLU、W2 与 combine。实现应能在对端零行时自前进。 |
| [Event Tensor](https://arxiv.org/abs/2604.13327)、[Why Residency Can Mislead](https://arxiv.org/abs/2611.00495)、[One Megakernel is Not Enough](https://arxiv.org/abs/2610.35336) | 将资源归属和数据就绪拆开。跨平台可借用的是实验方法。常驻可能增加波次数、全局同步与存储流量。保留同代码分段对照用于归因，GPU 数据不作为 950DT 性能结论。 |
| [NVLabs KDA 报告](https://arxiv.org/abs/2612.38337)与[裁判设计](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/docs/designing-judges.md) | 先做低成本静态检查与冒烟，再跑前置回归。开发者可见用例与独立留出集分开，性能采集隔离。TopK 同时检查索引、范围、唯一性和有效长度。微基准高分不能替代服务验收。 |

## 二、让常驻入口可以直接复用 R28

老实现把循环、初始化和计算绑定在同一个全局函数里。把这个入口再放入外层层循环会引入错误的启动边界。现在 [dual_bank.asc](../csrc/dual_bank.asc) 保留独立 ABI，负责初始化和分配 team。[attention_device.hpp](../csrc/attention_device.hpp) 提供设备函数，[paged_team_body](../csrc/paged.hpp#L717-L841) 每次只处理一个逻辑 team。

- 目标入口只包含公共头文件，一次 asc_init。1C2V 的三个角色必须以相同的 team、Plan、Rows 和 Packed 调用。team 由 token 和 head group 决定。传入物理 slots，count 是配对调度的 tile 数，须为正偶数。空压缩时保留滑窗，使用合法填充和屏蔽。
- team_boundary 只负责组内交接。跨 block 的发布放在每个 block 已退出本地循环之后，或按有明确消费者的输出分片单独放行。B63 等不等长循环中全体等待可能死锁。远端消费还需要对应通信域的可见性保证。
- 设备段应接入真实的索引映射、量化页和输出投影。R28 裸核、带映射和转换的 Attention、完整两层、全模型分别计时。先重测提取前后的输出、指令体积和时延，发现回退就检查内联与布局，不能沿用旧数值宣称达标。

## 三、把核心独占和缓冲生命周期写成可执行约束

将真实计划中一个有意义的窗口展开为 `mega/target40/mpmd.json`。覆盖阶段交接、首次复用及零任务分支，ID 中区分层、波次、角色和代次。下列最小例子表示两个不同物理单元可并行消费，下一次写入要等两个读者都结束。

```json
[
  {"id":"L2.publish","rank":0,"unit":"AIV","core":0,"writes":["r0.slot0"]},
  {"id":"L3.qk","rank":0,"unit":"AIC","core":0,"after":["L2.publish"],"reads":{"r0.slot0":"L2.publish"}},
  {"id":"L3.unpack","rank":0,"unit":"AIV","core":1,"after":["L2.publish"],"reads":{"r0.slot0":"L2.publish"}},
  {"id":"next.write","rank":0,"unit":"AIV","core":0,"after":["L3.qk","L3.unpack"],"writes":["r0.slot0"]}
]
```

[检查器](../rsi/mpmd.py)使用有向无环图的传递前驱。任意两个使用同一 (rank, unit, core) 的任务之间都要有明确顺序。reads 给出槽名和期待的生产者。每次复用必须晚于前一写入及全部读取。删除示例最后一项对 L3.unpack 的等待即可构造提前复用反例。跨卡时通过全局一致的槽名连接，使用物理 AIV 编号，不能把同一物理核的两种角色填成两颗核。

```bash
python3 rsi/mpmd.py mega/target40/mpmd.json
```

控制器在收到该文件时自动检查。检查仅覆盖声明的窗口，缺失计划不能视为通过资源验证。禁止按任意拓扑排序补造等待边。实际映射、DMA 完成、缓存可见性、跨卡收发、全部 block 能否同时驻留都需独立核实。服务裁判须对照编译产物和现场 trace。

## 四、B64 的首选策略及可推翻条件

每卡 64 行 × 8 卡 × Top6 得到每层 3072 个路由分派，384 个专家平均只有 8 行。Attention 每波 16 行时，平均每个专家每波只有 2 行。若每波重新执行整个专家路径，很可能损失权重复用。反过来，若等到整块才启动，绝大部分工作可能落在最后一波。

```bash
python3 tools/mega_route_replay.py --batch 64 --samples 40 --seed 41 --waves 1 2 4 --tile-m 16
python3 tools/mega_route_replay.py --input routes.jsonl --waves 1 2 4 --tile-m 16 --detail
```

第一条使用 40 组独立均匀选路，第二条需要[现场路由格式](MegaKernel_B64_EP8.md)。对每个专家总行数 m，整批访问计 1 次，跨波分块计 ceil(m/16) 次。只计末个非空波次之前能凑满整块的行数，分母为总分派数。计数不模拟到达时序、HBM 缓存和通信带宽。

| Attention 波次 | 每波独立跑专家的访问倍数 | 合并后每 M 块计一次的访问倍数 | 末波前可成整块的分派占比 |
| ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 1.0040 | 0 |
| 2 | 1.9641 | 1.0040 | 0 |
| 4 | 3.4618 | 1.0040 | 0.0521% |

先让前几波提前发送路由元数据和可安全发送的输入，目的端合并专家。等待期间尝试推进已就绪的共享专家或独立搬运。优先比较真实路由的 M=8/16/32、全批与四波早发。若热点专家提前成块且尾部等待下降，再在稳定行号、确定缓冲归属和完整可见后放行满块。尾块等所有来源封口。若最慢 rank 没有提速或者 HBM 重读增加抵消收益，回到按专家整批。物理分派有副本或动态映射时先调整回放模型。

### 在相同路由上比较 R64、R96 和 R128

先让现场完成 B64 同步修复与五项重入。此处仅离线评估路由专家，R 是同一次前向、每个源 rank 参与回放的活跃行上限。[现有入口](../csrc/target40/ep8_w4a4.hpp)和对称缓冲仍固定为 64，禁止直接传入更多行。用独立的 main 工作树运行[回放工具](../tools/mega_ep8_batch.py)，不切换在测工作树。

```bash
python3 tools/mega_ep8_batch.py --seed 41 --samples 40
python3 tools/mega_ep8_batch.py --input routes.jsonl
```

第二条沿用[物理路由格式](MegaKernel_B64_EP8.md)。普通解码与 DSpark 分文件。对每个 step、layer 分别按各源原序取前 R 行，缺行不补，超出部分截断。基准只在第 64 行切开，R96 对照 64+32，R128 对照 64+64。合并组把相同的行按目的专家聚合。不能把两个连续解码步拼成一批。看 `full_records`（八个源都满 R 行）和 `records_with_tail`（确有源贡献第 65 行），只有 B64 数据就无法推断真实扩批收益。

按[锁定 POD 布局](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/layout/mega_moe.hpp)的非低时延、Union 关闭路径，每专家 m 行形成 ceil(m/256) 个 M 块，按 16 行片段分配。[MAD](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/mega_moe.hpp#L1303-L1307) 的合计对齐行数为 16 × ceil(m/16)。每个 M 块按完整 W13、W2 和每 32 个值 1 字节的 UE8M0 计一次逻辑读取。权重块数和对齐行数分别按目的 rank 累加再取最大值，串行两段各自取最大值后相加，最后在层记录间取 P95。两段的最忙卡可能不同。

下表来自第一条命令的 40 条均匀合成记录。每行字节数按全机逻辑字节总数除以全机活跃输入行数，MB 取十进制。

| 每源 R | 每行权重 MB，分段 → 聚合 | 最忙卡对齐行数 P95，分段 → 聚合 | 聚合后有效行占比 |
| ---: | ---: | ---: | ---: |
| 64 | 14.097 → 14.097 | 800 → 800 | 49.8% |
| 96 | 18.622 → 9.400 | 1568 → 928 | 68.2% |
| 128 | 14.097 → 7.050 | 1584 → 1232 | 69.9% |

合成数据中，R96 到 R128 的每行逻辑权重下降 25%，最忙卡对齐行数 P95 除以 R 只从 9.67 降到 9.63。先用真实同一步路由检查倾斜和尾块。若 R96 已消除大部分填充，只有权重读取仍在关键路径时才优先试 R128。该模型不估计缓存命中、通信、共享专家、Attention、容量和等待时间。扩批须独立验证工作区、精度和单启动，并用实际 HBM 流量、最慢 rank 耗时及满足质量和 TTFT/TPOT P95 约束的有效吞吐裁决。原始路由留在受控环境，仅回传聚合统计。

### DSpark 同请求两条 Query 复用索引页的前提

[离线回放](../tools/mega_query_pair.py)固定每卡 64 行，比较同一批 32 个请求的两条连续目标 Query 分开读和成对读。仅模拟 H32、D128 索引打分。每对共享一张物理页表，首行页表须覆盖第二行的新增页。第二行可见原始长度为 n 时，L20 两行分别可见 n−1 和 n，C2 分别取整除 2。执行 `python3 tools/mega_query_pair.py --context 131072`，也可按请求顺序传入 32 个长度。

| 合成输入 | 索引 | 独立 → 成对的逻辑读页次数 | 独立 → 成对的 512 行 tile 数 | 沿用旧映射时冲突槽数 |
| --- | --- | --- | --- | --- |
| 32 × 128K | L20 | 131072 → 65536 | 16384 → 8192 | 0 |
| 32 × 128K | C2 | 65536 → 32768 | 8192 → 4096 | 0 |
| 1 × 128K + 31 × 1K | L20 | 5088 → 2544 | 636 → 318 | 50 |
| 1 × 128K + 31 × 1K | C2 | 2544 → 1272 | 318 → 159 | 50 |

每页 64 行。以上不计缓存、落选草稿、写回和等待，无法据此推算 HBM 实测或有效吞吐。现有普通解码每行一个请求，页表校验也拒绝共享页。不能只把 owners 改成相邻重复值。

- 锁定的 DeepGEMM 调度器以同请求末行长度切 KV。按每对末行统计 tile，切点写成偶数 Query 行号和 KV 行偏移。H32 两行正好填满 MAD_M64。[当前适配](../rsi/device.py)只维护一份 winners。双行需要分别按可见长度裁剪、更新 Top512 和 L20 块峰值，跳过零宽行。
- 同一对跨 team 时，[旧槽位](../csrc/target40/online.inc)会让同一 sub 的 (q=1, team=0) 和 (q=0, team=1) 写入同一处。离线方案使用 `4 * (q // 2 + team) + 2 * (q % 2) + sub`。请求与 team 单调，最大下标 251。按 256 槽对齐比原 192 槽每个工作区多 260 KiB。若落设备，分配、清零、发布和归并须一起改，双行归并按请求起点查切分。
- 按[现场报告](https://github.com/raindaywhu/Mega/issues/1#issuecomment-8302232942)的动态 UB 口径，假设 tail 为 215296 B，直接并排两份 8704 B 候选会达到 232704 B，超 224192 B 上限 8512 B。先完成普通单行的故障定位。双行另需验证缩减流水级数或移出部分状态后的空间、同步和流量成本。

[回归](../rsi/test/test_query_pair.py)可用 `python3 -m pytest -q rsi/test/test_query_pair.py`。具备锁定的本地源码包或生成头时，[CPU 对照](../tests/host/query_pair.cpp)逐 tile 核对实际调度器，用不可见位置的极大分数检验掩码，调用现有 feed 和 flush 后在 CPU 归并并对比逐行稳定排序。缺头时该项跳过。尚未验证设备端归并、KV 发布、投机回滚、精度和性能，保持普通解码与 DSpark 分开验收。

## 五、RSI 迭代与现场验收

旧版首关一次要求两层全部组件，难以保留中间成果。新版在同一真实链上设置[三个检查点](../rsi/l2_l3.md)，通过后继续[其余九个阶段](../rsi/mission.json)。每次构建先跑当前关，失败立即给首个差异。通过后逆序回归，最后同一候选和驱动换种子、换进程重跑当前关。合成数据与开发者可见的复测只用于开发。独立留出集由现场评测器保管。

| 现场实验 | 固定条件与输出 | 如何决定下一轮 |
| --- | --- | --- |
| 原生 A、同设备函数分段 B、全层单入口 C | 同权重、算子精度、请求与 KV 状态、拓扑、编译条件。分别给逐 rank launch、40 层覆盖、层内等待、热代码体积和最慢 rank 耗时 | 若 C 慢于 B，优先定位常驻资源、同步与取指。若 C 胜 B 但输 A，分解 Attention、MoE 及通信差距。B 只用于归因 |
| C 的静态调度消融 | 逐项切换全体交接与局部就绪、整批与分波早发、满块提前执行、跨层预取。每次只改一个机制 | 对照额外波次、HBM 读量、等待与最慢 rank，缺计数器时记录不可观测项。保留前版便于回退 |
| 完整服务 | 每卡 B64、DP8/TP1/EP8，长短混合，另列批量扫描。先关 profiler 计时，再单独采集 trace。质量、TTFT/TPOT P95 上限与稳态队列固定 | 按最终实际提交输出 token/s/卡晋级，投机拒绝、填充、回放不计。主干、普通整步、DSpark 整步分别报告 |

吞吐阶段过去要求先超过原生才能保留候选。现在先保留合格实测版本，新版本显著胜出后再次与原生同种子独立配对。控制器重算每组 ABBA 和总体收益，拒绝更换负载、放松时延上限或复用两次对照的证据。只有真实服务检验并显著超过原生才可标为 verified_service。细节见[现场协议](../rsi/SERVICE.md)。

本地总控按[交接指令](../rsi/START.md)启动。交接保留基线与候选摘要、设备与软件版本、首个错误位置、真实 trace 标识、约束、负结果和下一项实验。绝对目标未指定时按授权预算滚动搜索。设备、权重或服务验证缺失时明确说明缺口。
