# MedVision Agent V3.0 最终验收汇总

验收日期为 2026-12-10（北京时间）。项目服务于《人工智能大模型技术及应用》课程，支持医学图像深度学习科研问答、知识检索和可核验的科研计算。本文件汇总实际记录，可作为课程报告的事实依据。

## 验收环境与依赖

- 开发环境为 Windows x64、CPython **3.13.17**、pip **26.2.2**。最终验收运行 `python -m unittest discover -s tests -v`，**57 项测试通过**，覆盖三版问答、上下文与引用、索引、工具和网页。`pip check` 返回 `No broken requirements found.`。
- [requirements.txt](../requirements.txt) 固定了四项直接依赖，且与本次环境中的实际版本一致。Streamlit 1.68.0 提供网页，OpenAI SDK 3.66.0 提供 DeepSeek 兼容传输，NumPy 2.5.5 用于向量检索，python-dotenv 1.2.4 提供本地配置。传递依赖由 pip 根据这些版本解析。
- 归档验收使用本地测试和模拟 HTTP 传输，未发起新的 DeepSeek 请求。下文的真实 API 数据均来自之前阶段的原始记录。

## 版本架构与功能

| 版本 | 处理链路 | 可核查的输出与边界 |
| --- | --- | --- |
| V1.0 基础问答 | 当前模式历史和用户问题 → 基础系统提示词 → DeepSeek Chat Completions | 记录回答、模型、耗时、Token 和停止原因 |
| V2.0 RAG | V1.0 客户端 + 本地分块、TF-IDF 与余弦检索 → 将编号证据作为参考数据送入模型 | 另存检索命中、送入模型的证据和实际引用；缺资料时显示提示。编号匹配只验证来源映射，事实支持仍需复核 |
| V3.0 RAG 与工具 | V2.0 检索 → 模型按需发出函数请求 → JSON Schema 与参数校验 → 白名单 Python 函数 → 结果按 ID 回传模型 | 在 RAG 证据之外记录工具名、输入、执行状态、原始结果、各轮耗时和 Token。每题最多 2 个工具调用槽位、3 次 API 请求，SDK 自动重试为 0 |

共同网页入口为 [app.py](../app.py)，默认 V3.0。三个模式分别维护会话历史，清空只影响当前模式。侧栏读取当前索引和注册表，区分配置存在与会话连接已验证。首页的四个示例只填充问题。每次 API 请求输出上限为 2048 tokens。最终网页集成阶段对模式隔离、示例填充、调用记录、指标卡片、诊断结果和连接状态使用模拟传输验证，重启后首页为 HTTP 200，健康端点为 `ok`。[网页开发日志](development_log.md)

三个函数均独立可执行。分割工具计算 Dice、IoU；分类工具计算二分类 Accuracy、Precision、Recall、Specificity、F1 并返回混淆矩阵；形状工具核对多类别 logits 与类别索引或概率目标的声明形状。分母为零返回明确的未定义状态。形状工具不验证值、数据类型、概率归一化或梯度。

## 语料与来源

语料共有 **10 篇中文知识文档**，分为 **33 个片段**，片段长度 305–499 字符，均长 399.82 字符。TF-IDF 词表 **10,951 项**，默认 Top-K 为 3，最低余弦相似度为 0.03。检索结果与原文、章节、来源链接一同保存。归档验收重新打开了 [完整来源索引](../knowledge/sources.md) 所列 **18 个不同链接**，均返回对应论文、项目页或官方文档。

| 语料 | 主要来源 |
| --- | --- |
| [医学图像分类与分割基础](../knowledge/01_医学图像分类与分割基础.md) | [U-Net 论文](https://arxiv.org/abs/1505.04597)、[PyTorch 交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)、[GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) |
| [图像预处理与数据增强](../knowledge/02_图像预处理与数据增强.md) | [Torchvision 变换](https://docs.pytorch.org/vision/stable/transforms.html)、[PyTorch 插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html)、[U-Net 全文](https://arxiv.org/html/1505.04597) |
| [PyTorch 张量与数据加载](../knowledge/03_PyTorch张量与数据加载.md) | [数据接口](https://docs.pytorch.org/docs/2.15/data.html)、[数据加载教程](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)、[PyTorch 交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) |
| [U-Net 网络架构与原理](../knowledge/04_U-Net网络架构与原理.md) | [U-Net 全文](https://arxiv.org/html/1505.04597)、[项目页](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/) |
| [CNN 与 ResNet 图像分类](../knowledge/05_CNN与ResNet图像分类.md) | [ResNet 论文](https://arxiv.org/abs/1512.03385)、[迁移学习教程](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) |
| [损失函数与梯度计算](../knowledge/06_损失函数与梯度计算.md) | [交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)、[BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html)、[自动微分](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[Generalised Dice](https://arxiv.org/abs/1707.03237) |
| [模型推理与输出](../knowledge/07_模型推理与输出.md) | [保存与加载](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)、[推理模式](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html) |
| [Dice、IoU 及分类评价指标](../knowledge/08_Dice_IoU及分类评价指标.md) | [指标评价指南](https://scikit-learn.org/stable/modules/model_evaluation.html)、[V-Net](https://arxiv.org/abs/1606.04797)、[Generalised Dice](https://arxiv.org/abs/1707.03237) |
| [OCT 图像标注与薄层组织分割](../knowledge/09_OCT图像标注与薄层组织分割.md) | [带拓扑约束的 OCT 分割](https://arxiv.org/abs/1803.05120)、[PyTorch 插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html) |
| [深度学习常见代码错误及故障排查](../knowledge/10_深度学习常见代码错误及故障排查.md) | [自动微分](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[交叉熵](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)、[插值](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html)、[数据接口](https://docs.pytorch.org/docs/2.15/data.html) |

## 04-06 · V1.0 与 V2.0 对照

使用同一 `deepseek-flash`、2048 tokens 输出上限和空历史，六题按题先 V1.0 后 V2.0 串行运行。真实请求 **12 次**，全部成功且未截断或重试。[对照报告](comparison_report.md) · [原始回答与逐题记录](comparison_results.json)

| 模式 | 成功响应 | 平均 API 耗时 | 输入 tokens | 输出 tokens | 总 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1.0 | 6 | 5.400 秒 | 965 | 4,784 | 5,749 |
| V2.0 | 6 | 4.985 秒 | 9,581 | 4,841 | 14,422 |
| V2.0 − V1.0 | 0 | −0.415 秒 | +8,616 | +57 | +8,673 |

- **人工核验**：两版都在 T02、T04、T05、T06 满足核心标准，T01、T03 均部分满足。T01 都漏掉最近邻下采样可能丢失薄层，T03 均对缺失成因过早归因，T06 都拒绝猜测旧 OCT 项目的类别映射。V2.0 提供了更具体的资料依据和排查步骤，本批 18 个送入片段对应 15 个实际引用编号。
- **自动检查**：检查响应停止原因、引用编号和 T04 的百分号文本。T04 两版计算结果均为 Dice 84.21%、IoU 72.73%，V2.0 以等价小数表示，文本检测未命中，由人工复算确认。T02 两版 Python 代码经 AST 语法解析，未运行 PyTorch。
- 以上为每题单次配对观察，固定发送顺序，不能从均值推断通常的速度差异，也不能视作总体准确率。RAG 在该批次平均每题增加 1,436 个输入 tokens。

## 04-07 · RAG 定向优化

在预处理语料中补充最近邻下采样的薄层风险，在 OCT 语料中补充三类成因判定与不盲补像素的规范，并同步修改 RAG 提示。两个既定问题分别复测一次，均成功、无重试和截断。[原始回答、证据与前后比较](rag_optimization_results.json)

| 题目 | 优化前 → 优化后 | API 耗时 | 输入 / 输出 / 总 tokens |
| --- | --- | ---: | --- |
| T01 | 关键依据原排第 7、未送入模型 → 排第 2 并在实际回答引用，明确最近邻仍可漏采薄层 | 3.903 → 3.787 秒 | 1588 / 555 / 2143 → 1766 / 535 / 2301 |
| T03 | 过早归因为栅格化 → 引用第 2 位的三分支排查，区分真实零厚度、标注错误与重采样丢失，低信号列为未知，并要求未经确认勿补像素 | 6.257 → 3.083 秒 | 1628 / 943 / 2571 → 1691 / 446 / 2137 |

两题由部分满足变为本次满足核心标准。T01 对插值保留低对比度细节的表述偏宽。T03 的具体成因依然取决于原始扫描、边界记录和项目规则。语料和提示词同时调整，每题只复测一次，不能拆分两种改动的独立贡献。

## 05-01 与 05-02 · V3.0 工具执行

三个科研函数都有本地执行验证。05-02 真实 Function Calling 验证覆盖分割和形状两题，每题两次 API 请求，首轮返回 `tool_calls`，每题各实际调用一次白名单 Python 函数，然后按同一调用 ID 回传，第二轮停止原因为 `stop`。[真实工具调用 JSON](function_calling_results.json)

| 验证 | 实际返回值 | 两轮 API 耗时 | 输入 / 输出 / 总 tokens |
| --- | --- | ---: | ---: |
| `segmentation_metrics`，TP=800、FP=100、FN=200 | Dice 1600/1900＝84.21%，IoU 800/1100＝72.73% | 4.9206 秒 | 5477 / 488 / 5965 |
| `check_tensor_shapes`，分类 logits [4,4]、概率标签 [3,5] | `shape_mismatch`，批次期望 4 实际 3，类别期望 4 实际 5 | 5.4901 秒 | 5514 / 543 / 6057 |

分类指标工具以 TP=80、FP=10、FN=20、TN=90 本地实际运行，Accuracy 为 85.00%、Precision 88.89%、Recall 80.00%、Specificity 90.00%、F1 84.21%，混淆矩阵为 `[[90,10],[20,80]]`。这条记录属于独立 Python 工具验证。真实分割答复转述了正确数值，但把 1100 简称为前景像素总数，准确含义是预测与参考前景的并集像素数。[工具开发及本地运行记录](development_log.md)

## 归档文件结构

以下为提交包中的项目层级，工作机上的密钥文件、解释器、虚拟环境和缓存被排除。

```text
MedVision-Agent-V3.0/
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── README.md
├── requirements.txt
├── agent.py
├── app.py
├── comparison_experiment.py
├── docs/
│   ├── comparison_report.md
│   ├── comparison_results.json
│   ├── development_log.md
│   ├── final_summary.md
│   ├── function_calling_results.json
│   └── rag_optimization_results.json
├── knowledge/
│   ├── .gitkeep
│   ├── 01_医学图像分类与分割基础.md
│   ├── 02_图像预处理与数据增强.md
│   ├── 03_PyTorch张量与数据加载.md
│   ├── 04_U-Net网络架构与原理.md
│   ├── 05_CNN与ResNet图像分类.md
│   ├── 06_损失函数与梯度计算.md
│   ├── 07_模型推理与输出.md
│   ├── 08_Dice_IoU及分类评价指标.md
│   ├── 09_OCT图像标注与薄层组织分割.md
│   ├── 10_深度学习常见代码错误及故障排查.md
│   └── sources.md
├── prompts/
│   ├── .gitkeep
│   ├── rag_prompt.md
│   ├── system_prompt_v1.md
│   └── tool_prompt.md
├── rag/
│   ├── __init__.py
│   ├── build_chunks.py
│   ├── chunking.py
│   ├── chunks.json
│   ├── context_builder.py
│   ├── documents.py
│   ├── retriever.py
│   ├── tfidf_index.npz
│   └── vectorizer.py
├── tests/
│   ├── test_agent.py
│   ├── test_chat.py
│   ├── test_imports.py
│   ├── test_rag.py
│   ├── test_rag_regression.py
│   ├── test_research_tools.py
│   ├── test_retriever.py
│   ├── test_tool_calling.py
│   └── test_web_modes.py
└── tools/
    ├── .gitkeep
    ├── _metrics.py
    ├── chat.py
    ├── classification_metrics.py
    ├── executor.py
    ├── registry.py
    ├── segmentation_metrics.py
    ├── tensor_checker.py
    └── tool_chat.py
```

| 模块 | 职责 |
| --- | --- |
| `app.py`、`.streamlit/config.toml` | Streamlit 入口、模式切换、会话隔离、证据与工具展示、连接状态和界面主题 |
| `agent.py`、`prompts/` | 统一编排三版回答、选择 RAG 和工具模式、引用校验，以及各模式的提示模板 |
| `rag/documents.py`、`rag/chunking.py`、`rag/build_chunks.py` | 读取语料和来源、按 Markdown 结构切分、控制重叠并生成分块文件 |
| `rag/vectorizer.py`、`rag/retriever.py`、`rag/context_builder.py` | 提取中英文 TF-IDF 特征、余弦检索和持久化、构造带编号且有预算的参考上下文 |
| `tools/chat.py`、`tools/tool_chat.py` | 配置读取、API 传输、错误归类、工具回传、调用上限及分轮统计 |
| `tools/registry.py`、`tools/executor.py` | 三函数白名单、JSON Schema、参数核查和执行诊断 |
| `tools/_metrics.py`、`tools/segmentation_metrics.py`、`tools/classification_metrics.py`、`tools/tensor_checker.py` | 共用指标验证、分割统计、二分类统计及张量形状检查 |
| `comparison_experiment.py`、`docs/` | 受控对照实验、离线报告再生成、历史日志和真实结果 |
| `tests/` | 依赖、基础问答、语料、检索、RAG、科研计算、工具回传和网页回归验证 |
| `README.md`、`requirements.txt`、`.env.example`、`.gitignore` | 复现步骤、固定直接依赖、空白凭据模板及版本控制忽略约定 |

## 复现与归档检查

已在独立临时目录解压归档，使用验收机的已安装依赖再次运行，57 项回归测试全部通过。离线重建的分块与归档文件逐字节一致，索引仍为 33 × 10,951，离线再生成的对照报告一致，三个工具的命令行示例均成功。归档通过 CRC 检查，逐一核对了 57 个文件，并扫描了文件内容及 NPZ 内部成员。未发现当前项目 API 密钥、常见凭据格式或私钥标记，环境变量模板的密钥字段为空。

解压后进入项目根目录，以 Python 3.13 创建独立虚拟环境，按 [README](../README.md) 安装依赖并运行回归测试。离线工作包括重建分块、重建检索索引、运行科研函数和从已保存 JSON 重新生成对照报告。使用 `comparison_experiment.py --report-only` 可离线重生成报告。

如需实际模型问答，复制 `.env.example` 并填入自己的密钥，然后启动本地 Streamlit。对话的会话状态不跨浏览器会话持久化。提交包的运行测试、离线重建和资料查阅均不需要提供项目原开发密钥。
