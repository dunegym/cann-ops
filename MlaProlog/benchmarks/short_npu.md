# MlaProlog 短序列 NPU 对照测试

在已加载 CANN 环境的 Ascend 910B 上执行以下命令。Python 环境需要 NumPy 和与其 ABI 兼容的 ml_dtypes。GitCode 的 CANN 9.2.1 镜像实测可用 ml_dtypes 0.4.1。

```bash
# 从 MlaProlog 目录运行
(cd project/code && bash build.sh -j2)
DEVICE_ID=0 python3 benchmarks/short_npu.py --rows 5 6 7 8
```

用 `--code` 指向另一份已构建的 project/code 目录可以比较不同版本。每个测试点独立编译并运行示例，用种子 42 生成输入，保持 N=1、D=64、缓存容量 16 不变。T 的可选范围是 1 至 16。脚本复用样例的参考实现和误差阈值，另输出四个结果文件的 SHA-256 供逐字节比较。

每次调用重新获取 executor 并分配工作区。两个 ACL 事件包围算子调用，测量流上的时间，不含输入生成、工作区分配和结果下载。预热 5 次后采样 50 次，报告微秒数。每组最后一次调用的输出参与校验。不同进程的中位数可能受设备负载和频率影响，请交替复测。这里的样例不能替代 CANNJudge 十个测试点。

## 2026-12-20 GitCode 910B4

基线是 `efce6ed`，其算子与 CANNJudge 最佳提交 `6b26ea2b85ad43bbe0103966` 一致。以下是 Notebook 设备时间，不计入判题成绩。完整的进程中位数见 [910b4_short.csv](910b4_short.csv)。

- `panels8` 把独立累加七段的路径从最多 4 行扩展到 8 行。T=8 从 343.43 增至 416.73 微秒，撤回。
- `spec` 为 3、5、6、7 行增加常量行数的乘加循环。5 至 8 行的结果未显示稳定收益，撤回。
- `wide` 将首投影中最多 8 行的常规向量计算从每步 64 项改至 128 项，保留 BF16 双缓冲，用一份 FP32 转换区。7168 项的搬运轮数由 112 降到 56，1024 项的累加段边界不变。最多使用 107 KiB，低于 112 KiB 的转置表。T ≤ 4 仍使用原先的七段并行路径。

### 同一驱动交替复测

每个 T 依次运行 wide、ref、ref、wide、wide、ref。表中为每个版本三次进程中位数的中位数，单位为微秒。耗时降幅为正表示加速。36 组测试各自的四个输出与同形状基线的 SHA-256 完全相同。

| T | ref | wide | 耗时降幅 |
|---:|---:|---:|---:|
| 4 | 246.14 | 245.60 | 0.22% |
| 5 | 298.97 | 293.67 | 1.77% |
| 6 | 299.57 | 303.39 | -1.28% |
| 7 | 320.26 | 317.37 | 0.90% |
| 8 | 351.63 | 347.83 | 1.08% |
| 9 | 341.77 | 344.23 | -0.72% |

4 和 9 行的首投影未切换到新路径。两组对照也有波动，6 行在独立构建测试与交替复测中的变化方向相反。暂不替换默认内核。CSV 中 panels 和 separate 阶段的 run 按同形状同版本编号，paired 按每种形状内的全局执行次序编号。独立构建阶段的 31 组测试均通过参考程序验证，124 个输出在同形状下哈希一致。

在历史版本 `4fe9648` 的独立工作树根目录执行以下命令可复现 wide。后续的 join58 已对 5 至 8 行启用 K128，当前分支无需套用历史补丁。

```bash
git apply --check --directory=MlaProlog MlaProlog/benchmarks/short_k128.patch
git apply --directory=MlaProlog MlaProlog/benchmarks/short_k128.patch
cd MlaProlog
(cd project/code && bash build.sh -j2)
python3 benchmarks/short_npu.py --rows 4 5 6 7 8 9
```

## 多头与长序列

`--cases` 按 `samples/reference.py` 中前十个公开形状的编号运行，参数依次为 T、头数、缓存块大小、缓存块数和 D。输入沿用样例随机构造方式，不能据此推断线上隐藏数据或分数。与 `--rows` 互斥。

```bash
# 从 MlaProlog 目录运行，构建方法同上
python3 benchmarks/short_npu.py --cases 1 2 3 4 5 6 7 8 9 10
```

前四组覆盖短序列向量路径，5、6 组覆盖混合首投影，7 至 10 组覆盖常规 Cube 路径。具体分流受芯片核数和 Host 调度条件影响。每组单独启动进程，输出形状参数、计时分位数、参考校验和结果文件哈希。
