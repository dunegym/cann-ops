# MlaProlog 短序列 NPU 对照测试

在已加载 CANN 环境的 Ascend 910B 上执行以下命令。Python 环境需要 NumPy 和与其 ABI 兼容的 ml_dtypes。GitCode 的 CANN 9.2.1 镜像实测可用 ml_dtypes 0.4.1。

```bash
# 从 MlaProlog 目录运行
(cd project/code && bash build.sh -j2)
DEVICE_ID=0 python3 benchmarks/short_npu.py --rows 5 6 7 8
```

用 `--code` 指向另一份已构建的 project/code 目录可以比较不同版本。每个测试点独立编译并运行示例，用种子 42 生成输入，保持 N=1、D=64、缓存容量 16 不变。T 的可选范围是 1 至 16。脚本复用样例的参考实现和误差阈值，另输出四个结果文件的 SHA-256 供逐字节比较。

每次调用重新获取 executor 并分配工作区。两个 ACL 事件包围算子调用，测量流上的时间，不含输入生成、工作区分配和结果下载。预热 5 次后采样 50 次，报告微秒数。每组最后一次调用的输出参与校验。不同进程的中位数可能受设备负载和频率影响，请交替复测。这里的样例不能替代 CANNJudge 十个测试点。
