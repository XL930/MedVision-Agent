# MedVision Agent

本目录是独立部署副本。GitHub 与 Streamlit Community Cloud 的操作、访问密码、Secrets 和全局预算见 [在线部署说明](docs/deployment.md)。部署副本的网页必须先配置 APP_ACCESS_PASSWORD 并通过验证，API 凭据支持服务端 Secrets 与进程环境变量。

《人工智能大模型技术及应用》课程项目，面向医学图像分类、U-Net 图像分割及深度学习科研。网页提供基础问答、RAG 知识库增强、RAG 与科研工具三种模式。

## Windows 使用方法

在项目根目录打开 PowerShell，使用可用的 Python 3.13 解释器创建环境。若项目内已有 `.venv`，可从安装依赖的命令开始。若 `python` 命令指向 Windows 商店别名，将首行的 `python` 换成实际解释器的绝对路径。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

在 PyCharm 中选择 `.venv\Scripts\python.exe` 作为现有解释器。基础测试在本地运行，无需 API 密钥。后续接入 API 时，可复制 `.env.example` 为 `.env` 并填入自己的密钥。

提交归档仅包含项目文件。解压后使用已安装的 Python 3.13 创建新的 `.venv`，并按上面的命令安装四项固定版本的直接依赖。原开发目录的 `.venv` 使用项目内的 `.python\tools\python.exe`，如果继续使用原环境，请保留其基础解释器。归档回归测试使用模拟传输，无需创建 `.env`。

## 启动对话页面

如需使用真实问答，在项目根目录复制 `.env.example` 为 `.env`，再填写自己的 `OPENAI_API_KEY`。已有 `.env` 时直接使用现有文件。默认接口地址为
`https://api.deepseek.com`，默认模型为 `deepseek-flash`，可通过
`OPENAI_BASE_URL` 和 `OPENAI_MODEL` 显式配置。

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

打开 [本地页面](http://127.0.0.1:8501)，通过侧边栏选择运行模式。

- **V1.0 基础问答**使用基础系统提示词和该模式的会话历史。
- **V2.0 RAG 知识库增强**使用该模式的会话历史，并先检索本地知识库。回答下方可展开「知识检索结果」，分别检查命中的原文、实际发送给模型的资料和回答中使用的引用。无命中时，页面会显示提示，回答可依据通用知识。
- **V3.0 RAG 与科研工具**是默认模式。在 V2.0 基础上，由模型选择是否调用已注册的 Python 工具。回答下方显示模型请求、执行状态、输入参数和完整工具返回值。分割与分类指标以卡片展示，形状不匹配会列出具体维度。
- 三种模式各自保存浏览器会话内的历史。「清空对话」只清空当前模式。每轮 API 请求最多输出 2048 tokens，SDK 不自动重试。V3.0 的耗时及 Token 为该轮各次 API 请求的合计。

首页提供四个科研问题示例。选择示例只会填入输入框，确认发送后才调用 API。侧边栏显示当前模型、端点主机、连接状态以及工具数量。读取到配置时显示「尚未验证连接」，本会话使用当前配置收到成功响应后才显示「连接已验证」。

侧边栏从实际索引读取文档、片段和词表数量，并显示检索算法及参数。当前知识库包含 10 篇文档、33 个片段和 10,951 个词表特征，采用 TF-IDF 与余弦相似度，默认 Top-K 为 3、阈值为 0.03。

本地界面测试用 OpenAI SDK 的模拟 HTTP 传输，无需 API 密钥，也不会向 DeepSeek 发起请求。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_web_modes.py -v
```

## V3.0 科研计算工具

在项目根目录执行以下命令。三个工具也可作为 Python 函数导入，返回可序列化为 JSON 的字典。

```powershell
.\.venv\Scripts\python.exe -m tools.segmentation_metrics 800 100 200
.\.venv\Scripts\python.exe -m tools.classification_metrics 80 10 20 90
.\.venv\Scripts\python.exe -m tools.tensor_checker --task segmentation --logits-shape 4 4 256 256 --labels-shape 4 256 256
```

| Python 函数 | 输入 | 输出 |
| --- | --- | --- |
| `tools.segmentation_metrics.segmentation_metrics(tp, fp, fn)` | 非负整数计数，顺序为 TP、FP、FN | `counts` 及 `metrics.dice`、`metrics.iou` |
| `tools.classification_metrics.classification_metrics(tp, fp, fn, tn)` | 二分类非负整数计数，顺序为 TP、FP、FN、TN | `counts`、二分类 `confusion_matrix` 及 Accuracy、Precision、Recall、Specificity、F1。矩阵行是真实类别，列是预测类别，均按负类、正类排序，数值布局为 `[[TN, FP], [FN, TP]]` |
| `tools.tensor_checker.check_tensor_shapes(logits_shape, labels_shape, *, task, label_format="indices", expected_batch_size=None, expected_num_classes=None)` | 正整数维度序列。`task` 取 `segmentation` 或 `classification`，`label_format` 取 `indices` 或 `probabilities` | `valid`、`status`、`expected_labels_shape`、批次大小、类别数、空间形状及 `issues` |

每个指标提供 `value`、`numerator`、`denominator`、`status` 与 `reason`。可定义的指标用 0 到 1 的数值返回。分母为零时，`value` 为 Python `None`（JSON `null`），状态为 `undefined`，原因为 `zero_denominator`。

分割 logits 为 `[N,C,H,W]`，分类 logits 为 `[N,C]`，其中 `C >= 2`。整数类别索引的标签分别为 `[N,H,W]` 和 `[N]`。声明概率标签时，其形状应与 logits 完全一致。形状工具只检查传入的维度和声明约定。张量实际数据类型、类别值、概率归一化及梯度需要另行验证。此工具无需 PyTorch 环境。

Python 接口对格式错误或非法数值抛出 `TypeError` 或 `ValueError`。命令行对非法或缺少参数退出码为 2；形状输入有效但检查不匹配时，仍输出 JSON，退出码为 1。

### V3.0 自主工具调用

通过 Python 使用 V3.0。设置 `tool_config` 后会同时启用现有 RAG 和工具调用。执行下面的示例会向配置的 API 发请求。

```python
from agent import ToolConfig, answer_question
from tools.chat import Settings

answer = answer_question(
    Settings.from_env_file(),
    "我的分割实验TP=800、FP=100、FN=200，请计算Dice和IoU。",
    tool_config=ToolConfig(),
)
print(answer.reply.content)
```

模型可自行决定是否请求工具。程序只接受三个已注册的科研函数，并校验 JSON Schema 对应的字段、类型和值域。当前轮建议用阿拉伯数字给出计数，用方括号列出两个形状，并明确标签是类别索引还是概率。本地还会核对模型提交的数字或形状是否出现在本轮问题中，输入不足时提示补充。

默认每题最多 2 个工具调用槽位、3 次 API 请求，最后一次关闭新工具调用，SDK 不自动重试。`answer.tool_run.api_rounds` 记录模型请求、耗时和用量，`answer.tool_run.executions` 记录参数、是否进入本地函数、执行状态及返回值。`answer.reply` 汇总 API 耗时与用量，供应商缺失用量时汇总为 `None`。原有 V1.0 和 V2.0 调用方式仍适用。

## 课程报告与实验复现

[最终验收汇总](docs/final_summary.md)收录三版架构、文件结构、语料来源和实测对比。归档带有现成分块与索引。需要从语料重建，或从原始 JSON 重新生成对照报告时，可在项目根目录执行以下离线命令。

```powershell
.\.venv\Scripts\python.exe -m rag.build_chunks
.\.venv\Scripts\python.exe -m rag.retriever --rebuild
.\.venv\Scripts\python.exe comparison_experiment.py --report-only
```

`--report-only` 读取归档中的对照记录。`--run` 会发起真实 API 实验，离线验收无需使用。

## 目录

- `knowledge/` 存放科研知识资料。
- `rag/` 存放分块、检索索引及上下文构建模块。
- `prompts/` 存放提示词模板。
- `tools/` 存放科研计算工具与模型客户端。
- `tests/` 存放基础测试。
- `docs/` 存放开发日志和项目文档。
