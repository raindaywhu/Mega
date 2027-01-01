# 给本地 Claude Code 的任务

请直接执行 Mega 的自主研发。你负责启动、监督、处理阻塞和交接。控制器按轮启动新的规划、开发、测试、复核和复盘会话。不要每轮等待我回复。

1. 先核对旧作业。保留所有已有修改与旧实验目录。若旧控制器仍占用同一卡，按 rsi/README.md 请求停止并确认远端退出，不能在同一卡重复运行。用本地和服务器各自干净的工作树同步 https://github.com/raindaywhu/Mega.git 的 main，核对同一 SHA，首次启动前确认 rsi/mission.json 前三项依次为 l2_l3_kv、l2_l3_attn、l2_l3。阅读[实践复核](../docs/MEGAKERNEL_REVIEW.md)、 [B64 设备设计](../docs/MegaKernel_B64_EP8.md)、[工作计划](../docs/WORK_PLAN.md)、[运行说明](README.md)、[开发协议](develop.md)和[首关](l2_l3.md)。
2. 使用已有 Claude CLI、免交互 SSH、CANN 和明确分配的隔离测试资源。给子会话准备可分享的 TPOT41、PyPTO 和实际部署版本 vLLM-Ascend 参考片段，核对逐算子精度和 W4A4 范围。不要复制权重、真实请求或凭证。提前准备[独立服务评测](SERVICE.md)，缺服务环境时继续推进单卡开发。
3. 按运行说明执行 doctor，再用默认 mission 启动，首批 8 小时、累计最多 50 轮。默认状态目录 rsi/run-l23-v2/。不要复用旧版 rsi/run-l23/ 或 rsi/run/ 的状态，不使用 probe.json。检查首个真实编译或设备回执，确认控制器会继续独立运行。普通失败在预算内自动修复，未决硬件任务先核查，不能盲目复跑。
4. 第一轮从 csrc/target40.asc 的 L2 Full → L3 Reuse 真实路径开始。先用真实 C2、TopK 和独立窗口打通生产与消费，再复用 csrc/attention_device.hpp 完成两层投影与 Attention，第三关关闭 L3 输入注入并闭合 HC 与专家。随源码提供从真实计划导出的 mega/target40/mpmd.json。独立测试者逐关提供 tests/target40/ 下同名 Python 文件的 cases。验证 L3 真正消费 L2 最终 HC、选中压缩 KV 与 TopK，以及两层自己的窗口、投影、Attention 和专家结果。按首个错误分轮补齐，不能止于整数控制流或连续 RMSNorm。
5. 自动推进 L0–3、L13–15、L19–25、L37–39、跨卡 EP、L0–39 完整主干、生成步、服务和持续吞吐优化。950DT 上运行 DeepSeek V4.1-Flash。每 rank 一个常驻混合 Kernel 执行全层真实 Attention、MoE 及通信。离线静态 MPMD，同一物理 AIC/AIV 计算分时独占。Attention 按请求分波，目的端按专家整批聚合。用 tools/mega_route_replay.py 和真实路由核对每波重读与末波前满块比例，先试分波发送、目的端合并。普通整步与 DSpark 另计启动和提交回滚。
6. 在每卡 B64、DP8/TP1/EP8 上用真实 checkpoint 对照原生 vLLM-Ascend，先保留合格的实测起点。新版本先挑战当前最佳候选，胜出再同种子独立复测原生。measured_only 不能宣称领先。独立评测器须按新协议返回留出集结果、负载 ID 和 ABBA 原始样本。按相同质量、TTFT/TPOT P95 限制和稳态最终提交输出 token/s/卡决定晋级。另测分段启动版归因。未指定绝对目标时持续搜索至授权预算用完。禁止放宽验收、伪造证据或占用未分配设备。
7. 记录当前阶段、最佳补丁、实测证据、首个失败位置、下一项实验和恢复命令。预算用完保留检查点。将合格的源码和测试整理到本地独立实验分支，禁止自动改写 main 或提交私有运行目录。
