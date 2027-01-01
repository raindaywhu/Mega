# Mega 如何复用公开的 POD W4A4 MegaMoE

目标是 DeepSeek V4.1-Flash 在 950DT 上每卡 B64、DP8/TP1/EP8 高吞吐 Decode，最终每个 rank 一次启动完成 L0–39。这里交付的是可生成的原生设备函数、数据交接、编译检查和独立 EP8 差分程序。生产主入口仍在推进 L2→L3。开发机没有执行毕昇编译、八卡通信或整模评测。

## 先分清三份实现

| 核对对象 | 源码证据 | 工程结论 |
| --- | --- | --- |
| [DeepSeek 主仓 fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/mega/inference.py) | SymmBuffer 接受 fp8xfp4，W4 scale 有指数补偿 | 保留 A8W4 对照、投影、Gate 等 |
| [公开分支 develop/main](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/5b92e1354ea343784a65ec564bdd7ff173cd4ca8) | [setup.py](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/setup.py) 定义 deep_gemm_pod。[打包逻辑](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/scripts/pod_package.py)筛选 MegaMHC、MegaMoE 和依赖。源码目录仍叫 deep_gemm | 固定 5b92e1354ea343784a65ec564bdd7ff173cd4ca8，MIT，直接使用原生 A4 设备实现。默认 main 会错过这个分支 |
| [vLLM-Ascend 51133d9 的 A5 镜像](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/Dockerfile.a5#L149) | deep-gemm-pod 版本 0.1.6+gb2b3853.p4.cann9.3.0.20261222201300 | 在上述两仓可查历史中未定位到 b2b3853。公开实现能用于移植，对应 wheel 的逐项一致性待实机核对 |

[集成 PR](https://github.com/vllm-project/vllm-ascend/pull/25709) 与[适配代码](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/ops/fused_moe/deepgemm_mega_moe.py)把路由、共享两支分开。W4 权重标签 fp8xfp4、函数名 fp8_fp4_mega_moe 均不足以判定实际激活精度。核对 input_dtype、y_fp4 和实际 MMA。预检不导入现场包，只读取版本和可见文件，将 21 个原始头和 mega/inference.py 的 SHA-256 与原始公开文件比较，写在 preflight.json 的 packages.deep-gemm-pod.sources。缺失文件可能来自打包差异，哈希全相同也无法验证二进制和编译参数。

## 从 W4A8 改到 W4A4 要动哪些地方

可以沿用专家归属、计数前缀、供数与完成协议。直接用 POD 的整段实现可以一起保留相互依赖的格式和事件，省去独立重写下面五处。用 [inference.py](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/mega/inference.py)、[布局](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/layout/mega_moe.hpp)和[计算正文](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/mega_moe.hpp#L1560)交叉核对。

| 环节 | 已落实的变更 | 必测故障 |
| --- | --- | --- |
| mHC 输出 | 一次归一化保留 BF16 给 Gate、MXFP8 给共享、MXFP4 给路由。按 H32 存 UE8M0，两个指数拼一个 int16。路由用 BF16 输入、7.25 定标、E2M1 上限 6、中点取偶、偶列低半字节。共享用 448 | 交换两个 SF、按 6 定标、错序、零组。独立 MoE 调用的动态量化另测 |
| 对称输入 | [bind_pod_b64](../csrc/target40/pod_layout.hpp)将 mHC 写入 x、x_sf、x_A4、x_A4_sf 对应地址，Gate 的 6 个 int64 ID 和 FP32 权重直写同一根缓冲 | 不同根、旧 epoch、混淆字节和 int16 步长。带 EPLB、图像偏置或哈希路由时另接实际分支 |
| 权重 | [native_weights](../mega/pod.py)读取原始 gate∥up 和 down，按 N256 交织 gate/up 各 128 行。路由每个 NZ 内块为 32 B 的 K64。A8 控制用 16 B 的 K32，内部展开曾除以 64，指数需加 6。A4 原生直接使用原始指数 | 禁止向 A4 输入已经做过 A8 NZ 或 +6 补偿的张量。两者形状可能相同，需追踪权重来源。共享权重仍用 E4M3FN |
| 两次矩阵乘 | 原生 routed 使用 float4_e2m1x2_t，shared 使用 float8_e4m3_t。保留 Linear1 两半块 AIV 分工、路由权重乘法、SwiGLU clamp、[重定标](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/deep_gemm/include/deep_gemm/simd/mega_moe.hpp#L213)和 Linear2 的块内 K-major SF | 中间 SF 不能直接沿用输入的行布局。部署 clamp、权重折叠和 RMSNorm 必须按模型冻结 |
| Dispatch / Combine | [ep8_w4a4](../csrc/target40/ep8_w4a4.hpp)使用 8 rank、384 路由专家、1 共享、Top6、H5120、I2304、容量 64、MTE、Union 关闭。保留 32 组 1C2V 原协调机制 | rank 本地没有行也进入协议。核对每个专家实收行、回包、尾块、跨轮回收及最慢 rank |

[生成器](../rsi/device.py)将两个公开入口改为 mega_mhc_dual_stage 与 mega_moe_a4_stage，去掉独立启动和内部 asc_init，mHC 使用显式参数。隔离 include 目录、命名空间和三个 JIT 开关。公开代码按锁文件临时生成，保留 LICENSE，禁止把部署 wheel 中未知来源的实现写回仓库。

### 整体接入顺序

1. 外层初始化一次，按层表加载真实参数。从投影 mHC 的列 SF 切到专家 mHC 的两套行 SF。先为 BF16 输出、workspace、混合状态和权重分配独立有效地址，再调用 bind_pod_b64、hc_expert_b64。这个特化要求满 64 行，变长输入要重新特化或正确填充和屏蔽。
2. 确认所有生产者写完且全网格可见后运行 gate_b64。核实映射、路由缩放和掩码。Gate 写完必须完成跨核交接才能让 EP 读取，不能把单核 pipe barrier 当作全网格栅栏。
3. 所有 rank 同序调用 ep8_w4a4，保留派发到回收的原角色。初版每阶段独占整组核。先验证每个 EMPTY、跨核标志和远端读者的最后使用位置，再让下一层复用缓冲。注意同一编号的事件在不同阶段可能表示不同含义。
4. 将输出接入下一层残差和 HC。单次入口做两轮不同输入的测试、跨层扰动与恢复，再接入 40 层。禁止用下面的独立诊断包装器替代生产内联调用。RSI 从 l2_l3 要求 hc_a4，exchange40 起累计要求原生 ep。调用位置检查只证明源码中存在相应调用。

### 高吞吐要比较什么

- 每个真实路由输入行的数据加 scale 从 5120+160 降至 2560+160 B，少 48.48%。中间行从 2304+72 降至 1152+72 B。B64、Top6、无掩码时每源 rank 的 384 个逻辑分派少 960 KiB。这里未扣本地分派、重复目的 rank，也未计协议、填充、共享和回包。实际跨卡带宽及耗时以链路计数和 profiler 为准。
- host-check 计算出 POD B64 根缓冲 299892736 B，即 286 MiB。主仓 A8 对照 250 MiB。POD 对路由环按未压缩大小预留，改变实际行距，额外保留独立输入及通信区。不能按激活减半来缩小注册范围，也不能把跨仓差额全部归因于量化。各层串行安全复用一个根，不能申请 40 份。
- [JIT](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/csrc/jit_kernels/mega_moe.hpp#L34)会根据容量和通道自动选 LL。vLLM 的 kv_consumer 且 max_num_batched_tokens 小于 4096 时显式请求 LL。B64 是有效行数，和注册容量分开记录。这里固定 non-LL MTE 便于先做同路径差分。LL 需要 URMA 通道、行表及独立编译配置，不能靠切换布尔开关接入。服务对照必须包括实际部署的最快合格路径。
- 均匀 B64×8×6/384 平均每专家只有 8 行。先比较整批聚合与按波重复加载权重，测有效 MAD 行数、权重读取、AIV 定标、派发等待、Combine 尾部、取指和有效 token/s/卡。提前发起只在有独立资源、满块就绪和跨代安全时尝试。同一物理 AIC/AIV 计算分时独占。

## 复现及回传

在干净的 Mega 工作树执行。旧版 build/reuse 存在时先保留旧工作树。默认同步会直接抓取非默认分支对应的固定提交，可用 --pod 指向包含该 Git 对象的本地仓库。

```bash
python3 rsi/upstream.py sync
python3 rsi/upstream.py audit
python3 rsi/device.py --host-check
python3 rsi/upstream_check.py
python3 -m pytest -q rsi/test/test_pod.py rsi/test/test_device.py
```

CPU 覆盖双量化逐字节、两组真实权重尺寸的 NZ 与 SF、A8 负对照、调用证据、主机参数和直连布局。设备编译独立运行。SSH 控制器会预编译 pod_a4_probe.asc，检查 A8 与 A4 共存，默认单卡任务不会占用其他卡。EDGE_PASS 只针对 FlashMLA→Wo。

八卡差分需要一台独占 EP8 机器和**同一公开提交构建的独立测试环境**。先按[上游构建文档](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/5b92e1354ea343784a65ec564bdd7ff173cd4ca8/docs/megamoe-pod-inference.md)准备 CANN、torch_npu 和依赖。在上游仓库先 git checkout --detach 5b92e1354ea343784a65ec564bdd7ff173cd4ca8，再同步 deep-jit、magic_enum 子模块并构建 wheel。保留部署环境原版。向同版 Mega 工作树同步或复制并 audit 源码缓存。八个逻辑设备的顺序须与本机 rank 一致。

```bash
python3 rsi/device.py --host-check --build-pod
python3 -c 'from mega.check_pod import validate_sources; print(validate_sources()[1])'
TASK_QUEUE_ENABLE=0 torchrun --standalone --nproc-per-node=8 -m mega.check_pod
```

[八卡检查器](../mega/check_pod.py)比较同一测试环境中的上游入口与[独立设备入口](../csrc/pod_ep8.asc)。上游创建根、初始化哨兵、保持 HCCL 注册有效。即便选择 MTE，公开 Python 构造器仍可能准备 URMA，先检查初始化日志。逐 rank 核对根大小及 9 个视图偏移。合成矩阵每 rank 独立，路由权重的矩阵数据在 rank 内复用，scale 以 3 为周期变化。该测试针对移植、通信和重入，不能替代独立数学参考或真实 checkpoint。

- 顺序为均匀、热点、恢复。热点轮 rank 0 无本地行，仍接收 7×64×6 条路由，专家 0–5 各 448 条。每轮对比 BF16 输出、独立计算的 48 项接收直方图。诊断给定 clamp 10，关闭可选 RMSNorm。位级不一致先保留输入和首个差异，检查编译选项及规约顺序。
- 在受管作业中设置超时，挂起后检查各 rank 最后等待事件及卡健康。回传 8 条完整 JSON、Mega SHA、环境版本、wheel 和构建日志、每 rank 的首次失败点。头文件差异时先在隔离环境构建固定版，不能把未知版本的裸指针传入本程序。
- 之后单独对比生产 wheel 与同版原生实现，使用各自管理的缓冲。记录 B64 桶、容量、通信模式、量化与 profiler。只有真实 L0–39 单启动、正确性、生成质量、TTFT/TPOT P95 和配对吞吐证据齐备，才允许认定整体收益。
