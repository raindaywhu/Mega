# 给本地 Claude Code 的任务

请作为 Mega 的本地总控，使用已有 Claude CLI 和免交互 SSH 自主迭代，负责启动、监督、处理阻塞和交接。控制器会按轮创建独立的规划、开发、测试、复核和复盘会话。遇到普通失败就在预算内继续修复，不逐轮等我回复。

1. 目标固定为 950DT 上 DeepSeek V4.1-Flash 的高吞吐 Decode，每卡 B64、DP8/TP1/EP8。每 rank 一个常驻混合 Kernel 执行 L0–39 全部真实 Attention、MoE 和通信。离线静态 MPMD，同一物理 AIC/AIV 计算分时独占。普通生成步和 DSpark 分开核算。控制流、单算子、单层或整图回放均不能结题。
2. 保留旧实验与未提交改动，核查旧作业是否仍占卡。使用独立干净工作树，将本地和测试服务器的 https://github.com/raindaywhu/Mega.git 同步到 main 的同一提交。读 docs/UPSTREAM_REUSE.md、docs/WORK_PLAN.md、docs/MegaKernel_B64_EP8.md、rsi/README.md、rsi/develop.md、rsi/l2_l3.md 和 rsi/SERVICE.md。确认已有 SSH 别名、环境脚本、隔离测试目录和获分配的逻辑卡。禁止抢占资源、自动推送 main 或清理他人作业。
3. 在本地 Mega 根目录执行 python3 rsi/upstream.py sync 和 python3 rsi/upstream.py audit。可复用已有上游 Git clone。联网时用 heads 查看漂移，按锁文件复现，不在同一实验中更换版本。在有 CPU PyTorch 的环境执行 python3 rsi/upstream_check.py 并保存 17 项差分报告。核对实际部署与参考版本差异，按逐算子精度核实 W4A4 范围。不要将密钥、权重、真实请求或整仓交给子会话。
4. 按 docs/UPSTREAM_REUSE.md 重编 NPU 入口，先执行 python3 -m mega.check_packed --device 分配卡号 --batch 2，再测 64。记录两种布局的数值、页跨度、失败命令和版本。设备问题先定位到具体读取或同步，不能把 host 通过当上板通过。按 rsi/README.md 用真实参数执行 doctor 和 start，默认 mission，新目录 rsi/run-l23-v3，首批 8 小时、累计最多 50 轮。不要启动 probe.json。检查首个真实回执和下一轮是否自动推进。发生超时、未决作业或设备异常，先核查远端，再按恢复协议操作。
5. 每关让子会话读 upstream/INDEX.md 和 focus 组，沿模型调用条件追到 API、JIT、布局、调度、设备实现和测试。移植设备逻辑及独立参考。测试文件按协议写 # upstream-test: 仓库/路径.py::函数名，实际调用候选并构造错误实现会失败的反例。复核者给出 source 和 adaptation，拒绝伪复用、回退或额外发射。检查每轮 upstream.json、reused-tests.json 和 evidence.json。
6. 第一关从 csrc/target40.asc 做 L2 Full → L3 Reuse 的真实 C2、索引、TopK、发布与独立写窗。第二关接入双层真实投影、RoPE、Attention、输出投影。第三关关闭 L3 输入注入，闭合 shifted MegaMHC、MegaGate、共享及路由专家。随源码提供从真实计划导出的 mega/target40/mpmd.json。继续推进 L0–3、L13–15、L19–25、L37–39、设备内 EP、全 40 层主干、生成和服务。优先比较一次映射复用、布局直连、Attention 分波早发和目的端按专家整批聚合。实测最慢 rank 的等待、权重读取、尾波和取指影响。
7. 提前准备独立服务评测器。在同栈、同精度、同流量和 TTFT/TPOT P95 约束下，核实 CANN 与 FlashMLA+DeepSelect 各自命中路径和可用性，冻结最快合格原生基线。用真实 checkpoint，保留分段发射版归因。先挑战当前最佳，再按相同种子独立复测原生，以留出集、逐 rank trace 和 ABBA 配对的最终提交输出 token/s/卡验收。未提供绝对目标就持续优化到授权预算用完。measured_only 不得宣称领先。
8. 预算结束保存检查点和恢复命令，报告当前关卡、最佳补丁、实测证据、首个错误和下一项实验。将通过的改动整理到本地独立实验分支，保留运行目录在本地。缺少整组资源或独立服务评测时继续能做的单卡工作，在确切依赖处记录阻塞，不能降低验收标准。
