# CANN Ops

Ascend C 自定义算子工程、测试和 CANNJudge 提交工具。

| 路径 | 内容 |
| --- | --- |
| [`ConvTranspose2D/`](ConvTranspose2D/) | 二维转置卷积工程、提交脚本及 `bench/` 调测脚本 |
| [`MlaProlog/`](MlaProlog/) | MLA Prolog 工程、提交脚本及参考样例 |
| [`skills/`](skills/) | Ascend C 工程模板、CANNJudge 工具和 [`as_strided` 示例](skills/examples/as_strided/) |

两个算子均使用 `project/code/` 存放 Host、Kernel、构建脚本和测试，使用 `project/.cannjudge-project.json` 记录 CANNJudge 文件清单。提交脚本会校验清单中的只读文件，不要改动这些文件或转换其换行符。下载包、历史快照等本地资料保留在各算子的 `work/` 下，不纳入 Git。

## 构建与调测

在装有 Ascend CANN 工具链的 Linux 环境中加载 `set_env.sh`，进入对应算子的 `project/code/` 后运行 `bash build.sh`。设备端示例需要可用的 Ascend NPU；MlaProlog 的测试和依赖见[工程说明](MlaProlog/project/code/README.md)。

## CANNJudge 与离线测试

在仓库根目录安装 Python 依赖并运行工具的离线测试：

```bash
python -m pip install -r skills/cannjudge-submit/requirements.txt pytest
python -m pytest skills/cannjudge-submit/tests -q
```

按 [CANNJudge 工具说明](skills/cannjudge-submit/README.md)在本地登录后，可运行 `python ConvTranspose2D/submit.py --dry-run` 或 `python MlaProlog/submit.py --dry-run` 检查将要提交的文件。预检需要本地会话，但不会提交源码。

## 许可证

仓库保留原有 [MIT 许可证](LICENSE)。来自 [CANN 学习仓库](https://gitcode.com/cann/cann-learning-hub)的技能、示例和其他上游材料仍遵循各自的许可证和版权声明；CANN 社区许可证见 [`skills/LICENSE`](skills/LICENSE)。
