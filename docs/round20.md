# Round 20 — 原生打包 MXFP staging 接入生产单大内核

`csrc/paged.hpp` 与 `csrc/dual_bank.asc` 新增原生打包缓存路径，仍是一次
`__mix__(1,2)` 启动、同一五计划顺序与既有 `mega_paged` ABI：

- `paged<Plan,Rows,Packed=false>` 增加两个宽度入参（`cmp_width`,`win_width`），
  默认 BF16 路径逐字节不变；`Packed=true` 调用 `stage_pages_packed<Depth>`。
- `stage_pages_packed` 完整复用 Round 19 已验证序列：页表 ids → 双 bank
  （tile 1 为 SWA）打包行 gather（无效 slot 从 `zero` 读入全零行）→
  标量展开 scale → SIMD 向量解码 MXFP4/MXFP8 → UB→UB NZ 面板 →
  每 64 行半块一次 `ub2l1` 写入 L1 环槽；仍尊重 FILLED/RELEASED 环事件。
- 两个 bank 宽度可独立为 320 或 544（覆盖 320/320、544/544、320/544、544/320）。
- UB 布局：packed 34,816 B + scales 65,536 B + row-major 65,536 B +
  NZ 65,536 B + ids 4,096 B（IdTiles=8）= 235,520 B < 253,952 B。
- 新 ABI `mega_paged_q(..., plan, rows, cmp_width, win_width, repeat, stream)`
  与 `mega/attention.py::PagedAttention` 原生打包绑定；`host_test=True`
  仍走 `dequant_pages` 参考路径，原 46 项 host pytest 全部通过。

## 950DT 验证

- 5 个计划 × 4 种宽度组合 × tail 有效/无效两态，共 40 次 NPU 启动全部通过：
  计划间 bit-equal；相对 host dense 参考 maxdiff 0.00179–0.00250、NaN=0
  （与 BF16 staging 的数值量级一致）。
- `PagedAttention(... host_test=False, group_heads=64)` 打包 bank 五计划
  NPU 结果全部一致（maxdiff 0.00178608, NaN=0）。
- `build.sh npu` 通过；`build.sh host` + `pytest -q` **46 passed**。
- `mega.verify --suite smoke --paged-only` **PASS**；
  `--suite matrix --paged-only` 全 18 组 × 5 计划 **PASS**
  （输出 `/mnt/shared/c00507245/mega/r20_smoke.json`、`r20_matrix.json`）。
- 主路径 BF16 数值契约与 Round 10 性能不变；真实 replay/吞吐下轮验证打包路径。
