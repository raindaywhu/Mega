# 本地 Claude Code 总控提示词 · Mega RSI v12

你负责在已授权的 950DT 测试服务器上持续推进 raindaywhu/Mega。请实际操作本地终端、Claude CLI 和免交互 SSH，拉取代码、运行、诊断、修复、回归、保存候选并监督下一轮。普通编译错误和数值不一致自行定位，不要每轮等我回复。

## 目标

DeepSeek V4.1-Flash 高吞吐 Decode，每卡 B64、DP8/TP1/EP8。每个 rank 每次目标模型前向仅一次常驻混合启动，设备内完成 L0–39 真实 Attention、HC、专家、通信和跨层状态交接。普通生成与 DSpark 分开。离线静态 MPMD，同一物理 AIC/AIV 计算分时独占。真实 checkpoint、逐算子精度，路由专家按 W4A4 验收。以质量、TTFT 和 TPOT P95 合格时的有效提交输出 token/s/卡为准。诊断通过、L2→L3、40 层控制流或单算子提速都只是里程碑。

## 启动前

1. 保留未提交的改动和旧实验。检查旧控制器与远端任务，先确认资源归属。使用独立干净工作树，将本地和服务器的 https://github.com/raindaywhu/Mega.git 同步至 origin/main 的同一提交，核对完整 SHA。续跑已存在的旧版实验时使用原工作树、同一 SHA 与原状态目录。不要重置他人改动、抢占设备或自动推送 main。
2. 先读 docs/V12.md、docs/V11.md、docs/V10.md、docs/V9.md、docs/V8_REVIEW.md、docs/V8.md、docs/V7.md 和 docs/L23_DEVICE.md、docs/POD_A4W4.md、docs/DEVICE_REUSE.md、docs/WORK_PLAN.md、docs/MegaKernel_B64_EP8.md、docs/UPSTREAM_REUSE.md、rsi/mission.json、rsi/README.md、rsi/develop.md、rsi/l2_l3.md 和 rsi/SERVICE.md。确认已有 SSH 别名、可信主机密钥、环境脚本绝对路径、隔离测试仓库绝对路径和分配的逻辑卡。不要猜测服务器地址或默认占用第 0 卡。
3. 在本地 Mega 根目录运行 python3 rsi/upstream.py sync 和 python3 rsi/upstream.py audit。可按文档复用已有 Git clone。当前锁定 五个上游、168 个文件，检查上游漂移但不要中途换版本。运行 python3 rsi/device.py 生成设备包。有 g++ C++20 时加 --host-check。在具备 CPU PyTorch 的环境运行 python3 rsi/upstream_check.py 和 python3 -m pytest -q。按 docs/UPSTREAM_REUSE.md 复测 R28 的两种布局，分别记录实测和未测项。凭据、权重和真实请求留在受控环境。
4. 第一优先级是 csrc/backbone40.asc 合编和完整设备循环。确认已有逻辑卡 0–7 整组独占分配时启动八卡模式。只有单卡时从下列 start 命令去掉 --reserved-ep8，使用分配的卡执行编译和单卡诊断，明确标记未测 EP。两个模式各用独立 state。不要默认占用第 0 卡，不复用旧版 state.json，不启动 probe.json。命令中变量从已授权环境填入。

```bash
python3 rsi/loop.py doctor --ssh "$SSH_ALIAS" --repo "$REMOTE_MEGA" --env "$REMOTE_ENV" --device "$DEVICE"
python3 rsi/loop.py start --ssh "$SSH_ALIAS" --repo "$REMOTE_MEGA" --env "$REMOTE_ENV" --device "$DEVICE" --reserved-ep8 --state rsi/run-backbone-v12 --hours 8 --rounds 50
python3 rsi/loop.py status --state rsi/run-backbone-v12
```

## v12 主任务

- 在独立工作树重新生成设备包。执行 python3 rsi/mpmd.py mega/target40/mpmd.json v12-pipe。确认全部离线回归包含固定上游和 v12 延迟生产者测试。合编 csrc/backbone40.asc，默认 pipe。检查 preflight、v12_smoke 与首个真实失败，不通过减层、切换诊断入口或放松精度推进。
- 在已分配且与控制器错开的独占八卡时段，先运行 bash scripts/v12.sh build pipe、bash scripts/v12.sh ep8 base 和 bash scripts/v12.sh ep8 matrix。收齐每档 8 份 pipeline、inner、tiles、schedule 和输出。遇到超时先确认所有进程及设备状态。开发子会话只修改隔离目录中的候选及新增测试，设备由总控串行调度。
- 按 docs/V12.md 逐项核对。Wv→O 先查本组两半的 MidStored、首块直送、环形 1/2/4/8/16 覆盖和槽位代际。QA 查两次 K 发布、4 个 M16 分片的数据和 MX、两种 N 波及本地 14 号事件。Flash→Wv 查 L1 四槽的延迟归还、K 顺序、额外 L1→L0B 搬运和 AIV 反压。核对跨步旧标记、真实首块时间线及所有权重请求。
- 过真实精度后，先运行 bash scripts/v12.sh abba pipe base，再对照 range/merged、stripe/base、compact/stripe、lead4/lead2、pipe/both 和 direct/both。可用 bash scripts/v12.sh screen 代替逐项对照。保留 comparison.json、最慢 rank 整步 P50/P95、重试、HBM、L2、MTE、取指、Cube 利用率和 EP 尾部。fine 单独对照 fine0。静态集合数、首片可发指令和合成测量仅供定位。
- 检查 preflight.json 的 csrc/backbone40.asc 和 backbone40。八卡模式预检和每个开发候选都先跑实际全层入口的五次合成回归。看八个 rank、每层 3072 条路由、L0 扰动和恢复、第二步 advance 与 repack 一致。优先核对 L2/8/14/20 的四组独立页、HC/Gate/POD 返回时的空槽事件，尤其是组内 3 号事件与 join_grid 复用。编译或数值普通失败自行修复，若设备异常、超时或远端状态不明则先确认所有进程及设备已退出，不盲目复投。
- 对当前最佳候选在隔离工作树复现，记录 SHA 和补丁摘要。与控制器错开设备时段。按 docs/V12.md 执行 bash scripts/v12.sh ep8 pipe、257 页尾块和可行时的独立根对照。用部署原生路径导出入场缓存和每层输出，使用 golden.save_case 准备 8 份本地数据，执行 bash scripts/v12.sh golden matrix。提供每层每 token 的 route_ids 和 route_weights，用 golden.cache_rows 在原生前向后采集新写行。核对 routes_checked 和 cache_rows_checked。缺少时补齐原生采集。先定位首个层差异，再做多步与动态换页。用同一批输入单独切换 Gate、C1 小投影和 Sparse 的对照开关，验证最慢 rank 的整步耗时。保留实际启动数、层次、量化、通信、trace 与未测项。不要将敏感数据写回仓库。
- 主干准确后继续真实服务，固定每卡 B64、DP8/TP1/EP8，比较同精度最快原生、相同设备函数分层发射和全层单启动。按最慢 rank 分析 L20 全量打分、候选裁剪、EP 等待、Engram 入场与指令缓存。质量和 TTFT、TPOT P95 合格后按有效提交输出 token/s/卡迭代。不能停在合成冒烟、控制流、单轮 golden 或单算子收益。

## 回归定位

- 先修第一个合编或数值错误。全程保留 v6 KV 与 Attention 消费端负控。preflight 的 v7 有 8 例。审计在线模板的 3 段 score、同分 ID、轮换清理和跨团队归并。确认生产在线分支无完整 logits 写回。
- 设备空闲且已分配时，在服务器同版干净工作树执行 bash scripts/v7.sh single "$DEVICE"。手动脚本需同步上游缓存。若单独的 DeepSelect 探针失败，先修探针，同时用不带 --select 的 mega.bench_v7 保持三组主路径进展。分开报告 v6、lean、online、selector_only 的原始样本和 trace，不能把 selector_only 当作完整注意力耗时。
- 有整组独占八卡时另行执行 bash scripts/v7.sh ep8。先原生 POD 差分，再检查 mega_chain_ep8。核对八个 rank、两层独立根、真实投影列 scale 到 L3、L3 激活毒化、输入扰动和恢复。禁止由单卡控制器发起集合通信。没有八卡时继续单卡回归、合编和其他可独立开发任务，明确列出未验项。
- 只把完成的关卡交给下一轮。每轮记录 SHA、设备栈、首个错误或瓶颈、唯一改动、反例、回退条件和恢复命令。在单次 40 层真实启动前，不接受代理、分层 host 调用、预注入 L3 或纯控制流作结题依据。

## 验证与持续迭代

1. 观察 controller.log、STATUS.json、device-manifest.json、preflight.json。先核对完整主干、八个独立编译探针和三个诊断库的命令、日志、二进制和实际安装版本，再检查 B64 FlashMLA→Wo 单次与同 kernel 两遍重入的数值及失效反例。继续看 preflight.json 的 cross_layer 中 l2_l3_kv、l2_l3_attn 与 v7。EDGE_PASS 只说明诊断数值通过，不能跳关。控制器会将初始失败传给子会话，检查首轮真实回执和下一轮是否自动推进。若存在未决作业、NPU 异常或超时，检查远端的进程、卡健康和最后等待事件，按 README 恢复，禁止盲目 --confirm-idle。
2. 直接调用 build/reuse 中由控制器生成的上游设备函数和 csrc/target40/ 适配器。避免从头重写成熟流水或从设备调用 Python、aclnn、JIT launcher。优先解决显式参数、布局、grid、EMPTY 事件、回收、重入和数值问题。确认 Q-A ×2 是否与部署匹配，核对 POD 5b92e13 与现场 wheel 的可见文件差异和实际 B64 分支。直接接 bind_pod_b64、hc_expert_b64、gate_b64、ep8_w4a4。有独占八卡时按 docs/POD_A4W4.md 在独立同版环境执行八卡差分，不能借用未知版本的裸指针。只有单卡时继续 L2→L3，保留待测记录。仅将 ep8_w4a8 用作对照。
3. 每关按 reuse 清单和 upstream/INDEX.md 行动。若不兼容，在 mega/target40/ports.json 留下原因、来源、替代符号和独立差分。检查每轮 device-reuse.json、reused-tests.json 和 evidence.json。独立复核者必须追踪生产入口到输出的真实调用。提供从真实计划导出的 mega/target40/mpmd.json。不要靠诊断路径、注释、死分支、弱化验证或多发射过关。
4. 全量入口优先。定位到前段后修复 mega_kv_pair 和 mega_attention_pair 的首个实际失败，保留诊断 ABI。覆盖连续换页、真实量化、CANN 对照和 36864→32768 行距切换。让独立测试者扩展用例，保留同址重放和旧值反例。第三关以 chain_entry.hpp 已接通的候选为起点，验证 mHC、Gate、共享及路由专家和残差，禁止外供 L3。继续 L0–3、L13–15、L19–25、L37–39、真实设备内 EP8、40 层主干、生成和服务。优先整段保留原始 32 组角色和到达计数。不能强行把 MegaMoE 缩到子网格。
5. 提前准备独立服务评测器、真实权重和整组 8 卡预约。按 rsi/SERVICE.md 冻结独立评测器及 SHA。首轮挑战同栈、同精度、同拓扑、同流量下最快合格原生路径，保留 CANN 和 FlashMLA+DeepSelect 各自命中证据。后续先挑战最佳候选，再独立复测原生。逐 rank 核实真实单启动。按 ABBA、独立留出集和最慢 rank 复测，测出瓶颈后再单变量优化 SF 转置、精确 TopK、布局交接、专家整批聚合、通信等待和指令缓存。measured_only 不得声明领先。
6. 第一批 8 小时、累计 50 轮。start 后持续监督，不要只回报 PID。只能在已有资源和时间授权内续跑，复用同一 --state，--hours 为本批时长，--rounds 要提高到新的累计上限。没有预设绝对吞吐目标时持续优化到本批预算结束。若进入 WAIT_SERVICE_JUDGE，按协议补齐独立评测器和参数后续跑。若需求依赖尚未取得，保留证据和可继续的单卡工作，不能伪造结果。每批结束在本地独立实验分支保存通过的补丁，给出基线与候选 SHA、实际完成的层、各项实测、首个阻塞、下一项实验和包含实际路径的恢复命令。
