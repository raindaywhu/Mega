# TPOT41 Target 40L 的 B64 独立移植

这个候选把 TPOT41 SuperKernel B 的目标模型部分接入 Mega 的普通解码。现场对照仍是合编修复树。当前只验证了 CPU 端源码生成、ABI、状态推进和依赖顺序，尚缺 Bisheng、真机重入、权重与性能证据。此版本保留当前的 POD 协议，故障 412 仍可能复现。

## 源码边界

[生成器](../rsi/tpot41.py)锁定 yanghaomai/tpot41 的 `cb359e13139aff5140347babd84ad809746020c3`。只读取两份本地源码并验证文件摘要。生成的片段留在构建目录，不分发上游源码。缺文件或版本不同则停止。

| 来源 | 直接使用 | B64 的修改 |
| --- | --- | --- |
| [SuperKernel B](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/super_target_pair_b.asc#L82-L133) | 1C2V 混合入口、调度属性、五个输出指针、最终排空 | 入口沿用 Mega 两个参数和 32 个 block。普通解码收尾用 L39 collapse，去掉投机验证、seed 和 LM Head |
| [Target 40L](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L857-L884)及[层尾](https://github.com/yanghaomai/tpot41/blob/cb359e13139aff5140347babd84ad809746020c3/csrc/fused_target_40l.asc#L1301-L1311) | 64 B LayerMeta、初始化、设备层循环、Normal 与 Indexed 分支、五路状态更新与返回 | 元数据与 Record 交错，desc_ptr 存表内字节偏移。保留 L0 零输入与单位混合。L1、L14 走 Engram，L2/8/14 走 C2，L20 走 C1，L24/28/32/36 重选 |
| [设备适配](../csrc/target40/tpot41_b64.hpp) | Mega 的 HC、QKV、稀疏 Attention、Wo、Gate、原生 W4A4 EP8 | TPOT41 的 6 行、单 cursor、TP8 归约和专用预取都不适用于 64 个独立请求。每请求独立位置，TP1 全头，路由与回传走 EP8。两条 Attention 路径共用一处专家调用 |

此候选没有移植 TPOT41 的算术内核和跨层预取。先验证层表、状态与同一份 B64 计算绑定，再按实测确定后续移植点。两版各自重新 pack，禁止混用指针表、动态库和工作区。

## 移植到现场合编修复树

[早期合编实测](https://github.com/raindaywhu/Mega/issues/1#issuecomment-8298893755)已发现全局入口的指针别名会触发 Bisheng 地址空间检查。TPOT41 分支有自己独立的全局入口，故在该入口也显式写出两个 `__gm__` 指针。普通 C++ 回放会抹掉地址空间，只能另外检查生成声明。主机和设备编译时分别断言 LayerMeta、Frame 和 SymBuffer 的关键字段偏移。这些检查不能证明两端 Record 的全部字段一致。

本分支从 main 派生，不含仅现场可见的其他入口合编修复。合入独立副本时，必须保留现场版 host 绑定、AIV 到达、在线暂存布局及实际启动的动态 UB 参数。若出现 `<<<32,0,stream>>>` 覆盖现场分配、直接的 AIV PIPE_S 到达或 UB 未覆盖，在上板前停止。不要将原版的启动量直接套到重编产物。

## 独立工作树

先核对本地合编补丁、AIV 到达与动态 UB 分配。只在独立副本中合入本候选，遇到同一入口冲突时逐项保留现场修复。沿用锁定的 Mega 源码包。在工作树外准备对应版本的 TPOT41 源码，令 `TPOT41_ROOT` 指向含 csrc 的目录。无需执行上游构建脚本。

```bash
export MEGA_TPOT41_SRC="${TPOT41_ROOT:?}"
python3 -m pytest -q rsi/test/test_tpot41.py rsi/test/test_backbone.py
```

检查测试没有跳过。主机使用真实层表打包和设备循环，计算阶段由检查参数的函数代替。检查 8 个模拟 rank、2 和 40 个通信根、126 和 128 列输入、L39 输出及所有阶段交接。CPU 无法验证硬件调度属性、设备可见性和数值精度。

只有现场具备独立构建条件才编译，命令不启动设备作业。

```bash
unset MEGA_V10_PROFILE MEGA_V11_PROFILE MEGA_V12_PROFILE
MEGA_TPOT41_B64=1 bash scripts/v9.sh build grid
```

在原有准入和预算内，偏移诊断完成且现场可以开展主干对照时，固定相同修复、输入、2 或 40 个根与编译选项。只切换 `MEGA_TPOT41_B64`。0 为原 Mega grid，1 为本候选。两者各自使用独立工作树和既有 v9 grid 的 ep8 入口。禁止和 v12 pipe、跳过等待、索引取模或计数清零实验混测。检查每卡加载的库摘要，候选回执的 `tpot41_target` 必须与锁定 SHA 一致。原 Mega 应为空。混合组拒收。

同一 412 再现则保留现场基线，转查共用的 EP8 收发。只在一侧失败则记录首个分歧层、阶段、编译配置和 UB 余量。调度属性与入口都不同，不能单独归因于层表。出现设备异常立即停止，不绕过等待，不从故障上下文回读。仅在 8/8、每卡 40 层、每层 3072 路由及五项重入通过后做同一真实参考的逐层精度、连续步进与无采集计时。服务验收另看质量及 TTFT/TPOT P95 合格时的有效输出 token/s/卡和整机吞吐。DSpark 另计。
