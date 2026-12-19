# MlaProlog 判题记录

[单题榜](https://cannjudge.cn/public/ladder_december/mla_prolog/ranking)采用最佳提交。记录时，`global_rope`（`6b2665e985ad43bbe0b0e261`）排名第 19，得分 15.11。上一阶段的 `round1` 排名第 20，得分 13.27。排名和分数会随榜单变化。

`cannjudge.csv` 按提交顺序记录平台的 time 原值，保留五位小数。只有 10 点全通过时才列出耗时合计。各版本均为单次提交，设备负载会影响比较。平台分数以榜单为准。`fused8.patch` 是针对历史版本 `round1` 的实验补丁，当前代码已经包含该优化。

## 当前路径

- T 小于 48 或不满足 Cube 条件时走向量路径。容量允许时利用 Query 暂存投影，并延迟写回与投影重叠的结果行。
- Cube 路径在前两次 Query 投影中重算靠近 BF16 舍入边界的元素。重算范围按数值大小调整，末次投影由 Fixpipe 直接写回。
- D 为 64 或 128 且临时空间足够时，先同步全部向量核，再计算 RoPE。按从后到前的顺序分批展开 Q，使每批的目标区间避开尚未读取的输入。每个头的前 128 列最后写回。
- D 为 256 时保留独立 Workspace。尝试原地展开的三个版本在第 9 点遇到 ACL 507057，根因尚未确认。

## 复核

在仓库根目录运行 `python -m pytest MlaProlog/tests skills/cannjudge-submit/tests -q`。CPU 测试覆盖分块、UB 容量、展开顺序、转置和重复索引等调度逻辑。硬件精度以 CANNJudge 为准，未覆盖所有合法输入组合。
