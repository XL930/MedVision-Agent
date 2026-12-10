# MedVision Agent V2.0 专业语料来源索引

## 来源与用途

链接于 2026-12-10 核对。论文用来说明原始架构和方法，官方文档用来核对接口语义和张量约定。正文中的手算数字、合成张量和排错情景为教学示例。

| 语料 | 主要内容 | 用途 | 来源 |
| --- | --- | --- | --- |
| [医学图像分类与分割基础](01_医学图像分类与分割基础.md) | 任务边界、标签形状、病例级划分 | 设计数据集、训练目标与评价口径 | [U-Net](https://arxiv.org/abs/1505.04597)、[交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)、[分组划分](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) |
| [图像预处理与数据增强](02_图像预处理与数据增强.md) | 强度处理、图像与 Mask 插值、同步增强 | 检查标签对齐和薄层保留 | [Torchvision 变换](https://docs.pytorch.org/vision/stable/transforms.html)、[插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html)、[U-Net 全文](https://arxiv.org/html/1505.04597) |
| [PyTorch 张量与数据加载](03_PyTorch张量与数据加载.md) | 张量维度、类型、批处理和 Windows 多进程 | 定位数据加载和形状错误 | [数据加载接口](https://docs.pytorch.org/docs/2.15/data.html)、[数据加载教程](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)、[交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) |
| [U-Net 网络架构与原理](04_U-Net网络架构与原理.md) | 编码解码、跳跃连接、尺寸对齐 | 区分原版架构和带填充实现 | [U-Net 全文](https://arxiv.org/html/1505.04597)、[大学项目页](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/) |
| [CNN 与 ResNet 图像分类](05_CNN与ResNet图像分类.md) | 卷积、残差块和迁移学习 | 选择分类骨干和微调方案 | [ResNet](https://arxiv.org/abs/1512.03385)、[迁移学习教程](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) |
| [损失函数与梯度计算](06_损失函数与梯度计算.md) | 硬标签与软标签、损失归约、计算图 | 核查损失输入和梯度更新 | [交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)、[二元交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html)、[自动微分](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[Generalised Dice](https://arxiv.org/abs/1707.03237) |
| [模型推理与输出](07_模型推理与输出.md) | 权重加载、解码、滑窗和坐标恢复 | 复核部署时的掩码及元数据 | [保存与加载](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)、[推理模式](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html) |
| [Dice、IoU 及分类评价指标](08_Dice_IoU及分类评价指标.md) | 重叠公式、空掩码、聚合和分类阈值 | 固定指标实现及报告口径 | [scikit-learn 评价指南](https://scikit-learn.org/stable/modules/model_evaluation.html)、[V-Net](https://arxiv.org/abs/1606.04797)、[Generalised Dice](https://arxiv.org/abs/1707.03237) |
| [OCT 图像标注与薄层组织分割](09_OCT图像标注与薄层组织分割.md) | 边界标注、薄层缺失和厚度误差 | 逐阶段审查薄层及评价有效列 | [OCT 拓扑约束分割](https://arxiv.org/abs/1803.05120)、[插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html) |
| [深度学习常见代码错误及故障排查](10_深度学习常见代码错误及故障排查.md) | 数据读取、断梯度、标签语义及薄层排查 | 建立最小复现和修复验证 | [自动微分](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)、[插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html)、[数据加载](https://docs.pytorch.org/docs/2.15/data.html) |

## 旧 OCT 项目资料

当前语料没有采用旧项目的类别表、标签编号或实验结果。若后续需要项目专用知识，应根据原始标注手册与实验记录补充可追溯来源。
