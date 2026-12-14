# 环境、任务与可复核范围

[返回项目说明](README.md) · [最小检查](scripts/check_synthetic.py) · [依赖版本](pyproject.toml)

## 从最小检查开始

在仓库根目录创建独立环境，使用 Python 3.10 至 3.12。以下是 Linux 或 macOS 终端示例。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4
python scripts/check_synthetic.py
```

合成场由一个可解析求导的多项式生成。脚本将场值、参考源项和有效掩码送入评测器，逐项比较预期值和状态。缺少参考源项和缺少预测的用例应分别返回 EXCLUDED 和 FAIL。

安装可编辑包及 SciPy 后，可以再运行参考评估器的 25 项自检，覆盖零点偏移、面积加权、跨组汇总及错误处理。

```bash
python -m pip install -e . scipy==1.11.4
python -m tokareconbench --help
python -m rdsbench.evaluation.ref_metrics --self-check
```

## 扩展测试与训练

训练依赖包含 PyTorch 2.9.1。按机器与驱动选择兼容的 PyTorch 构建，完整训练建议使用 Linux 和 CUDA。运行下列命令前检查项目锁定版本与本机环境。

```bash
python -m pip install -e '.[train,test]'
python scripts/fetch_gnot.py
python -m pytest tests
```

[测试](tests/common/test_data.py)通过临时构造的矩形边界、虚拟通道与模拟输入检查数据读取。涉及真实设备静态文件的集成检查仅在本地提供对应文件时启用。上述 GNOT 命令从固定的上游提交获取 3 份源码，下载内容只保存在 `third_party/optional/`，每个文件均需通过脚本内的 SHA-256 检查。[校验清单](src/tokareconbench/gnot_lock.py) 分别记录上游 LF 原始文件与 Windows CRLF 副本，任一其他内容均会被拒绝。

## 接入经授权的本地数据

1. 参考 [native-bundle.example.json](configs/common/native-bundle.example.json) 创建本机配置。按域准备原始文件、清单、分组划分和缓存索引。示例路径均需改为本机路径。
2. EXL 仿真域通过 `data.SIM.mapping` 与 `data.SIM.geometry` 读取设备元数据。实验域通过任务中的 `prepare.real` 提供 `root`、`release`、`inventory`、`mapping` 和 `geometry`。读取器会校验清单、通道维度、单位和时间轴。示例见 [T3 配置](configs/tasks/T3.json)。请在 Git 工作区之外保存受限文件。
3. 同一炮或轨迹的相关时间片应在同一划分内。使用训练源域拟合归一化参数，验证与测试沿用冻结版本。重新评测需匹配数据版本、原始划分、权重、配置、评估协议及缺失值处理。
4. 论文任务 T4 对应代码 T5，论文 T5 对应代码 T4。配置中的 `Full` 及按组抽样预算不能直接解释为论文的 5% 时间片微调。按论文复现还需目标训练子集的实际抽样清单。模型注册表也包含主表之外的实现。

## 运行流程示例

以下命令展示代码 T2 的调用顺序。须先填写本地数据和输出路径，并准备支持相应模型的运行环境。最后一条命令中的检查点路径请替换为实际选中的权重。

```bash
python -m tokareconbench prepare --config configs/tasks/T2.json
python -m tokareconbench normalize --config configs/tasks/T2.json
python -m tokareconbench train --config configs/tasks/T2.json --model FNO --seed 1101 --device cuda:0
python -m tokareconbench evaluate --checkpoint /path/to/selected.pt --split test --output outputs/T2/FNO-test
```

跨域比较时同时报告可用样本数、失败数和几何结构提取成功率。全场误差与几何距离可能给出不同排序，不能用一个指标推断其余指标。
