# TokaReconBench · 托卡马克平衡重建的迁移评测

[合成数据示例](scripts/check_synthetic.py) · [任务配置](configs/tasks/) · [评测代码](src/tokareconbench/common/evaluation.py) · [运行说明](REPRODUCIBILITY.md) · [第三方实现](third_party/README.md)

在仿真数据上准确重建磁通场的模型，换成真实测量后还能保持精度吗？如果换一台装置，少量目标域数据能提供多少帮助？

TokaReconBench 将 ITER-like 仿真、EXL-50U 仿真与实验、MAST 实验纳入同一评测框架。五项任务覆盖域内重建、同一装置的仿真到实验迁移，以及跨装置迁移。除了比较磁通场，还检查梯度、等离子体边界和物理方程的一致性。

## 从一个反例看迁移误差

在 EXL-50U 的两项任务中，U-Net 在仿真域内的相对磁通误差为 **0.8837%**，零样本迁移到实验域时为 **10.64%**。更换评测指标还会改变模型排序。

| 任务与模型 | 磁通相对 L2 误差 ↓ | 边界 HD95 ↓ |
| --- | ---: | ---: |
| T2 · 仿真域内 · U-Net | 0.8837% ± 0.029% | — |
| T3 · 仿真到实验 · U-Net | 10.64% ± 0.32% | 2.519 ± 0.23 cm |
| T3 · 仿真到实验 · GNOT | 18.99% ± 1.2% | 1.873 ± 0.27 cm |

T3 上 U-Net 的全场误差更小，GNOT 的边界距离更小。HD95 衡量最后闭合磁通面（LCFS）的边界偏差，只统计成功提取边界的样本。表中横线表示此处未摘录该项。比较几何指标时还需要关注提取成功率。

数值摘自论文修订版架构对照主表，按三个训练随机种子报告均值与标准差。百分数由原始无量纲误差乘 100 得到。T2 和 T3 的评估样本来自不同分布，样本之间没有一一对应关系。论文分别比较八种模型架构和四种损失设置，损失对照只选取其中三种架构。

## 五项任务如何对应

**论文和这版代码对最后两项任务的编号不同。** 为兼容已有实验配置，代码沿用原编号。查找脚本时先按训练域与评估域定位。

| 论文 | 训练域 → 评估域 | 目标域适配 | 代码入口 |
| --- | --- | --- | --- |
| T1 | ITER-like 仿真 → 同域仿真 | 域内 | [T1](configs/tasks/T1.json) |
| T2 | EXL-50U 仿真 → 同域仿真 | 域内 | [T2](configs/tasks/T2.json) |
| T3 | EXL-50U 仿真 → 同装置实验 | 零样本 | [T3](configs/tasks/T3.json) |
| T4 | ITER-like 仿真 → EXL-50U 仿真 | 目标训练集时间片的 5% | [T5 预训练](configs/tasks/T5.json) · [T5 迁移](configs/tasks/T5-target.json) |
| T5 | MAST 实验 → EXL-50U 实验 | 目标训练集时间片的 5% | [T4 预训练](configs/tasks/T4.json) · [T4 迁移](configs/tasks/T4-target.json) |

目标域的 5% 是论文的评估设置。仓库提供各阶段的配置示例，其中包括其他预算。原始运行所用的划分、权重和选模记录未随附。参见[代码中的任务定义](src/tokareconbench/common/config.py)及[复现实验的条件](REPRODUCIBILITY.md)。

## 用合成场验证指标

在仓库根目录使用 Python 3.10 至 3.12。若已经安装 NumPy，可直接运行第二条命令。整个检查无需训练、GPU 或实验数据。

```bash
python -m pip install numpy==1.26.4
python scripts/check_synthetic.py
```

脚本通过真实的 `score_frame` 评测入口，对同一个解析磁通场做五种可控变化。

| 输入变化 | 应观察到的结果 |
| --- | --- |
| 磁通增加常数 | 对齐参考零点后，相对误差为零 |
| 幅值增加 10% 并叠加常数 | 四项相对误差均为 0.1 |
| 参考源项加倍 | 磁通不变，源项一致性误差变为 0.5 |
| 缺少参考源项 | 对应指标记作 EXCLUDED |
| 缺少预测 | 该帧记为 FAIL |

最后一行应为 `PASS: 5 cases, 20 checks`。这些检查验证计算与异常处理逻辑。论文表格中的分数需要完整评测集和训练好的模型才能重新计算。

## 代码导读

| 环节 | 实现 |
| --- | --- |
| 数据与划分 | [原生数据读取](src/tokareconbench/common/readers.py) · [统一缓存](src/tokareconbench/common/data.py) · [归一化](src/tokareconbench/common/preprocessing.py) |
| 训练与迁移 | [模型适配](src/rdsbench/) · [训练流程](src/tokareconbench/common/training.py) · [损失项](src/tokareconbench/common/loss.py) |
| 磁通与物理一致性 | [场误差](src/tokareconbench/common/evaluation.py) · [GS 算子](src/tokareconbench/common/gs.py) · [参考源项](src/tokareconbench/common/gs_sources.py) |
| 几何与分析 | [T1 几何评测](paper_extensions/geometry_t1/) · [EXL 几何评测](paper_extensions/geometry_exl/) · [固定预算实验](paper_extensions/analysis/) |
| 验证 | [测试用例](tests/) · [参考评测器](src/rdsbench/evaluation/ref_metrics.py) · [合成场自检](scripts/check_synthetic.py) |

## 材料范围与来源

本仓库收录论文工作的代码整理版。原始实验和仿真数据、评审样本、设备几何与映射、实验清单、模型权重及未公开原稿均不随代码分发。使用真实数据时需另行获得相应访问授权。

SetONet 与 PlaNet 的源码保留各自的 [SetONet 许可](third_party/sources/SetONet/LICENSE) 和 [PlaNet 许可](third_party/sources/planet-equil/LICENSE)，版本及文件校验值见 [LOCK.json](third_party/LOCK.json)。GNOT 通过[独立脚本](scripts/fetch_gnot.py)按固定版本获取。
