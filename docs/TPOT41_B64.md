# TPOT41 Target 40L 的 B64 独立移植

这个候选把 TPOT41 SuperKernel B 的目标模型部分接入 Mega 的普通解码，支持 v9-grid 和 v12-pipe 两档。现场对照仍是合编修复树。已在 CPU 比较两档跨层数值与调度顺序，尚缺 Bisheng、真机重入、权重与性能证据。两档共用原 POD 收发，故障 412 仍可能复现。[第八轮复核](https://github.com/raindaywhu/Mega/issues/1#issuecomment-8308471183)的发布诊断优先，保持在测树独立。

## 源码边界

[生成器](../rsi/tpot41.py)锁定 yanghaomai/tpot41 的 `cb359e13139aff5140347babd84ad809746020c3`。只读取两份本地源码并验证文件摘要。生成的片段留在构建目录，不分发上游源码。缺文件或版本不同则停止。

| 来源 | 直接使用 | B64 的修改 |
| --- | --- | --- |
| [SuperKernel B](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/super_target_pair_b.asc#L82-L133) | 1C2V 混合入口、调度属性、五个输出指针、最终排空 | 入口沿用 Mega 两个参数和 32 个 block。普通解码收尾用 L39 collapse，去掉投机验证、seed 和 LM Head |
| [Target 40L](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L857-L884)及[层尾](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L1301-L1311) | 64 B LayerMeta、初始化、设备层循环、Normal 与 Indexed 分支、五路状态更新与返回 | 元数据与 Record 交错，desc_ptr 存表内字节偏移。保留 L0 零输入与单位混合。L1、L14 走 Engram，L2/8/14 走 C2，L20 走 C1，L24/28/32/36 重选 |
| [设备适配](../csrc/target40/tpot41_b64.hpp) | Mega 的 HC、QKV、稀疏 Attention、Wo、Gate、原生 W4A4 EP8 | TPOT41 的 6 行、单 cursor、TP8 归约和专用预取都不适用于 64 个独立请求。每请求独立位置，TP1 全头，路由与回传走 EP8。两条 Attention 路径共用一处专家调用 |

此候选没有移植 TPOT41 的算术内核和跨层预取。先验证层表、状态与同一份 B64 计算绑定，再按实测确定后续移植点。两版各自重新 pack，禁止混用指针表、动态库和工作区。

## 跨层数值回放

[测试](../rsi/test/test_tpot41.py)用主机编译的真实打包器和 TPOT41 循环，先以八个模拟 rank、2 和 40 个通信根做 ABI 和参数检查，再用模拟 rank 3、两个根、B64 合成输入做[数值回放](../rsi/test/tpot41_numeric.py)。每档各跑 126 列普通模式和 128 列路由采集模式。四种组合逐层比较 HC 给 QKV 的输入、FFN 残差、有序 Top6 和权重，最后比较 L39 收尾向量。五项的原始字节摘要分别一致。扰动已观测的 L0 MoE 输出后，串行对照首错为 L1 的 hc_attn_input。

| 与串行 CPU 对照的差异 | 本次合成回放最大逐行相对 L2 |
|---|---:|
| HC 给 QKV 的输入 | 0.14057% |
| FFN 残差 | 0.07025% |
| 有序 Top6 权重 | 0.00653% |
| L39 收尾 | 0.09520% |

L1、L14 查表和注入、历史移位及 L39 收尾使用主机编译的设备函数。pipe 在 L1 提前投影 L14，使用独立窗口。Engram 投影、两次 HC 与 Gate 使用 CPU 公式，和串行参考共享部分数学实现。Wo 和 MoE 输出由固定种子提供，未计算实际注意力、W4A4 或跨卡通信。以上差异衡量主机回放与串行参考的差异，两档之间没有观察到差异。无真实权重精度结论。

## 静态调度审查

两入口复用 [reset_step 和 normal_qkv](../csrc/target40/backbone_entry.hpp)。首层重置活跃票据，普通层首个 Flash 读取按 Q 头波次取得依赖。测试把编译后循环记录的每条外层边与静态计划逐项比对，检查 32 组 AIC、AIV0、AIV1 分时独占和两种 Gate 宽度下的依赖。另用 [96 线程协议回放](../tests/host/inter_sync.cpp)交替五次启动、污染旧票据，核对清零写者、握手和排空。主机线程模型无法验证 NPU 缓存可见性、实际核间偏斜或停顿。

- 关闭采集时，两档的外层全网格会合为 319 和 0。采集另加 40 次，两档都不能用采集路径计时。
- pipe 仍有 108 次向量集合和 32 次 Q 波次。再计入 QKV 内部 40、HC 收尾 80、Gate 40、载荷回收 40，合计 340 个已识别的集合事件。它们的参与范围不同，不能当作 340 次全网格等待。
- 按 [v12_counts](../rsi/mpmd.py) 静态模型，pipe 的 v12 新增票据至少读 18,880 次、写 9,280 次。Wv 在 Flash 尾部前可安排 16 条 MAD，GM 权重仍读一遍，L1 到 L0B 的额外权重和尺度搬运分别为 320 MiB 和 10 MiB。能提前执行多少、是否拖慢尾部，需在相同入口测量。

## 移植到现场合编修复树

[早期合编实测](https://github.com/raindaywhu/Mega/issues/1#issuecomment-8298893755)已发现全局入口的指针别名会触发 Bisheng 地址空间检查。TPOT41 分支有自己独立的全局入口，故在该入口也显式写出两个 `__gm__` 指针。普通 C++ 回放会抹掉地址空间，只能另外检查生成声明。主机和设备编译时分别断言 LayerMeta、Frame 和 SymBuffer 的关键字段偏移。这些检查不能证明两端 Record 的全部字段一致。

Frame 中 Record 以对齐的字节存储表示，起点仍为 64 B。主机编译检查非标准布局偏移。两处 AIV flag 3 到达已采用 MTE3，等待保留 S，若现场已修复则核对等价性。分支不含仅现场可见的其他合编修复。合入独立副本时，保留现场版 host 绑定、在线暂存布局及实际启动的动态 UB 参数。若出现 `<<<32,0,stream>>>` 覆盖现场分配、直接的 AIV PIPE_S 到达或 UB 未覆盖，在上板前停止。不要将原版的启动量直接套到重编产物。

## 独立工作树

先核对本地合编补丁、AIV 到达与动态 UB 分配。只在独立副本中合入本候选，遇到同一入口冲突时逐项保留现场修复。沿用锁定的 Mega 源码包。在工作树外准备对应版本的 TPOT41 源码，令 `TPOT41_ROOT` 指向含 csrc 的目录。无需执行上游构建脚本。

```bash
export MEGA_TPOT41_SRC="${TPOT41_ROOT:?}"
python3 -m pytest -q -s rsi/test/test_tpot41.py rsi/test/test_backbone.py rsi/test/test_inter_sync.py rsi/test/test_v12.py
```

检查测试没有跳过，并确认 host_only 有四组结果。具备原版生成头时另运行 `python3 rsi/check_inter_sync.py --root . --generated` 排查直接的 PIPE_S 到达。还须核对产物，扫描不覆盖宏展开或实际指令。

只有现场具备独立构建条件才编译，命令不启动设备作业。

```bash
unset MEGA_V10_PROFILE MEGA_V11_PROFILE MEGA_V12_PROFILE
MEGA_TPOT41_B64=1 bash scripts/v9.sh build grid
# 后续独立的 pipe 副本，不能覆盖 grid 产物
# MEGA_TPOT41_B64=1 bash scripts/v12.sh build pipe
```

在原有准入和预算内，计数定位完成且现场可以开展主干对照时，固定相同修复、输入、2 或 40 个根与编译选项。只切换 `MEGA_TPOT41_B64`。0 为原 Mega，1 为本候选。先在 v9 grid 比较入口，取得八卡完整参考后再在 v12 pipe 内比较入口。两者各自使用独立工作树。禁止跨档同时切换入口，禁止与跳过等待、索引取模或计数清零实验混测。检查每卡加载的库摘要，候选回执的 `tpot41_target` 必须与锁定 SHA 一致。原 Mega 应为空。混合组拒收。入口只开放单档 build、ep8、golden，未开放性能矩阵。

同一 412 再现则保留现场基线，转查共用的 EP8 收发。只在一侧失败则记录首个分歧层、阶段、编译配置和 UB 余量。调度属性与入口都不同，不能单独归因于层表。出现设备异常立即停止，不绕过等待，不从故障上下文回读。仅在 8/8、每卡 40 层、每层 3072 路由及五项重入通过后做同一真实参考的逐层精度、连续步进与无采集计时。服务验收另看质量及 TTFT/TPOT P95 合格时的有效输出 token/s/卡和整机吞吐。DSpark 另计。
