# MedVision Agent V3.0 在线部署说明

本目录是独立云部署副本。从课程提交 ZIP 解包后添加部署配置、访问密码与进程级 API 预算，原项目及其 ZIP 保留。部署入口为 app.py，V1.0、V2.0、V3.0 沿用原模型调用、RAG 及三个本地工具。

## 兼容性核验

- 路径以 Python 的 pathlib 和模块位置解析，入口 app.py、提示词、knowledge 中文文件、rag/chunks.json 与 rag/tfidf_index.npz 使用仓库内相对位置。提交时保留文件名大小写和 UTF-8 文件名。
- requirements.txt 保留 Streamlit 1.68.0、OpenAI 3.66.0、NumPy 2.5.5、python-dotenv 1.2.4。以 Debian Linux x86-64、glibc 2.31、CPython 3.13 为目标检查依赖标记和 PyPI wheel。对本地已解析版本的 45 个相关软件包均找到目标可用 wheel。此核验读取 PyPI 元数据，未安装软件包或运行 Linux 容器。云端依赖最终解析仍以部署日志为准。[Community Cloud 依赖](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [NumPy 2.5.5 发布文件](https://pypi.org/project/numpy/2.5.5/#files) · [PyArrow 26.0.1 发布文件](https://pypi.org/project/pyarrow/26.0.1/#files)
- Community Cloud 的部署高级设置提供 Python 版本选项。部署时明确选 3.13，以避免使用默认版本。当前未创建仓库、上传文件或在 Community Cloud 启动应用。[Community Cloud 部署步骤](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## 服务端 Secrets

将下列 TOML 放入 Community Cloud 的 Advanced settings → Secrets。两个空白值应仅在平台设置界面填写，老师只需要网页访问密码。服务器进程环境变量也可设置同名键。进程环境变量优先于 Streamlit Secrets，本地 .env 仅作为模型参数的离线兼容来源。网页访问控制从 Secrets 或进程环境读取，部署不需要 .env。[Secrets 管理](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

~~~toml
OPENAI_API_KEY = ""
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL = "deepseek-flash"
APP_ACCESS_PASSWORD = ""
API_MAX_CALLS = 20
API_TOKEN_BUDGET = 60000
~~~

APP_ACCESS_PASSWORD 为空时网页拒绝进入，输错密码时无法访问问答控件或调用模型。使用独立的强随机密码，通过私下渠道告知老师。验证仅对当前浏览器会话生效，退出访问会清除该会话状态。若仓库或应用需要限制可见范围，另外按学校或课程要求配置平台访问权限。[Community Cloud 共享设置](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## 全局 API 与 Token 预算

- API_MAX_CALLS 和 API_TOKEN_BUDGET 均为正整数，默认分别为 20 次、60,000 tokens，作用域为整个服务进程，所有登录会话和 V1.0、V2.0、V3.0 共用。V3.0 的工具往返按每次供应商请求独立计数，原有单题 API 上限与关闭 SDK 重试的行为照旧。
- 发送前加锁预留额度。预留量按消息及工具载荷的保守字符序列化估算、协议余量和设置的最大输出量合计。额度不足直接拒绝。收到实际 usage 时按报告用量回结并释放余额。错误、超时或未提供 usage 时保留该次预留开销。并发会话不能同时占用同一额度。
- 该过程不会调用远端 tokenizer。输入量是保守估算，不是供应商计费保证。如果供应商报告实际用量超过预留，会记录实际用量并禁止该进程继续发送请求。额度仅覆盖通过网页发送的请求。
- 刷新网页、切换模式、退出登录不会重置额度。服务重启、重新部署、休眠后若平台重新启动进程，则重新计数，多个副本各自计数。修改预算需重启生效。需要跨进程或跨重启的硬性累计额度时，须使用持久化共享计数或供应商侧配额。

## 后续部署步骤

1. 先在浏览器登录本人 GitHub，并完成本机 Git 提交身份和推送授权。如有要求，创建仅自己可见的私有仓库。当前检查未列出 Git Credential Manager 的 GitHub 账户，GitHub CLI 未安装，浏览器登录状态未验证。
2. 初始化本部署副本为本地仓库后，先用 git status --short --ignored 核对忽略项，再暂存并用 git diff --cached --name-only 检查提交清单。确认只提交本副本，排除 .env、.streamlit/secrets.toml、.venv、.python、缓存、密钥文件和原始提交 ZIP。不要使用强制添加忽略文件，也不要提交真实密钥、密码或终端截图。提交复核完成后再推送到你自己创建的 GitHub 仓库。
3. 登录 Streamlit Community Cloud 并授权访问选定仓库。选择仓库、分支、入口 app.py，在 Advanced settings 选择 Python 3.13，并在 Secrets 粘贴上述键值。保存后创建应用。
4. 首次部署查看依赖构建和应用日志。用无痕窗口检查未登录和错误密码均不能访问问答，随后使用老师的访问密码验证界面。确认通过后再向老师提供 HTTPS 访问地址与密码，建议分开传递。

## 本地验证

使用已经安装依赖的 Python 3.13，在本部署副本的根目录运行：

~~~powershell
python -m unittest discover -s tests -v
python -m pip check
~~~

本地可用 .streamlit/secrets.toml 或同名进程环境变量配置访问密码和 API。没有 API 凭据时仍可用密码检查界面以及运行模拟测试。Windows 验收使用 Python 3.13.17，Git 为 2.56.0.windows.4。部署副本通过 64 项测试，其中包括未配置或错误密码拦截、通过 Streamlit Secrets 登录和退出、无 .env 配置、共享预算并发及服务进程间的重置约定、逐请求限额和无 usage 保守计费。测试使用本地模拟传输，未调用 DeepSeek。
