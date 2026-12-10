import json
from hashlib import sha256
from urllib.parse import urlsplit

import streamlit as st

from agent import Answer, RagConfig, answer_question
from rag.retriever import Retriever
from tools.chat import ChatError, Reply, Settings, ask
from tools.cloud_access import cloud_settings, configured_budget, require_access
from tools.cloud_budget import limit_api_requests
from tools.registry import REGISTRY
from tools.tool_chat import ToolConfig, ToolRun


BASE_MODE = "V1.0 基础问答"
RAG_MODE = "V2.0 RAG 知识库增强"
TOOL_MODE = "V3.0 RAG 与科研工具"
HISTORY_KEYS = {BASE_MODE: "history", RAG_MODE: "rag_history", TOOL_MODE: "tool_history"}
EXAMPLES = (
    ("计算分割 Dice 与 IoU", "我的分割实验 TP=800、FP=100、FN=200，请计算 Dice 和 IoU。"),
    ("评估二分类模型", "二分类实验 TP=80、FP=10、FN=20、TN=90，请计算分类指标并解释混淆矩阵。"),
    ("核对概率标签形状", "分类模型输出为 [4,4]，浮点概率标签形状为 [3,5]，请检查是否匹配。"),
    ("排查 OCT 薄层缺失", "OCT 薄层在最近邻下采样后消失，怎样区分重采样丢失、标注错误和真实零厚度？"),
)
METRIC_NAMES = {
    "dice": "Dice", "iou": "IoU", "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "specificity": "Specificity", "f1": "F1 Score",
}
SHAPE_ISSUES = {
    "logits_rank": "Logits 维数", "labels_rank": "标签维数", "logits_class_count": "Logits 类别数",
    "expected_batch_size": "Logits 批次大小", "expected_num_classes": "Logits 类别数",
    "batch_mismatch": "标签批次大小", "class_mismatch": "标签类别数", "spatial_mismatch": "标签空间尺寸",
}
EXECUTION_STATES = {
    "ok": "执行成功", "invalid_arguments": "参数验证失败", "unknown_tool": "工具未注册",
    "execution_error": "执行失败",
}


def show_reply_details(reply: Reply):
    input_tokens = reply.input_tokens if reply.input_tokens is not None else "未返回"
    output_tokens = reply.output_tokens if reply.output_tokens is not None else "未返回"
    total = f" · 合计 {reply.total_tokens} tokens" if reply.total_tokens is not None else ""
    st.caption(
        f"{reply.model} · 耗时 {reply.seconds:.2f} 秒 · "
        f"输入 Token {input_tokens} · 输出 Token {output_tokens}{total}"
    )
    if reply.finish_reason == "length":
        st.caption("回答达到输出长度上限，可能不完整。")


def show_source(filename, section, similarity, links, *, label="", text=None):
    st.markdown(f"**{label + ' ' if label else ''}{filename}**")
    st.caption(f"{section} · 相似度 {similarity:.4f}")
    if text is not None:
        st.markdown(text)
    if links:
        st.markdown(" · ".join(f"[来源 {i}](<{url}>)" for i, url in enumerate(links, 1)))


def show_evidence(answer: Answer):
    if not answer.retrieved_chunks:
        with st.expander("知识检索结果 · 未找到相关知识"):
            st.write("本轮没有命中的知识片段，也没有发送或引用知识库资料。")
        return

    with st.expander("知识检索结果"):
        retrieved, sent, cited = st.tabs([
            f"检索命中（{len(answer.retrieved_chunks)}）",
            f"发送给模型（{len(answer.context_sources)}）",
            f"回答引用（{len(answer.citations)}）",
        ])
        with retrieved:
            for rank, hit in enumerate(answer.retrieved_chunks, 1):
                if rank > 1:
                    st.divider()
                show_source(hit["filename"], hit["section_title"], hit["similarity"],
                            hit["source_links"], label=f"{rank}.", text=hit["text"])
        for tab, references, empty_message in (
            (sent, answer.context_sources, "未发送知识片段。"),
            (cited, answer.citations, "本轮回答没有可核验的知识库引用。"),
        ):
            with tab:
                if not references:
                    st.caption(empty_message)
                for ref in references:
                    show_source(ref.filename, ref.section_title, ref.similarity, ref.source_links,
                                label=ref.label)


def show_tool_result(result: dict):
    if "metrics" in result:
        metrics = list(result["metrics"].items())
        for start in range(0, len(metrics), 3):
            group = metrics[start:start + 3]
            for column, (name, metric) in zip(st.columns(len(group)), group, strict=True):
                value = metric["value"]
                help_text = "分母为零" if metric["reason"] == "zero_denominator" else None
                column.metric(METRIC_NAMES.get(name, name), "未定义" if value is None else f"{value:.2%}",
                              help=help_text, border=True)
    if result.get("scope") == "shape_only":
        if result["valid"]:
            st.success("张量形状匹配")
        else:
            st.warning("张量形状不匹配")
        st.caption(f"实际标签 {result['labels_shape']} · 预期标签 {result['expected_labels_shape']}")
        for issue in result["issues"]:
            label = SHAPE_ISSUES.get(issue["code"], issue["code"])
            expectation = (f"预期 {issue['expected']}" if "expected" in issue
                           else f"最小值 {issue['minimum']}")
            st.write(f"{label}：{expectation}，实际 {issue['actual']}。")


def show_tool_run(run: ToolRun):
    requests = [request for round_ in run.api_rounds for request in round_.requested_tools]
    st.caption(f"API 请求 {len(run.api_rounds)} 次 · Python 执行 {sum(x.executed for x in run.executions)} 次")
    if not requests:
        if run.status == "ok":
            st.caption("本轮未调用科研工具。")
        return

    executions = {execution.call_id: execution for execution in run.executions}
    with st.expander(f"工具调用记录（{len(requests)}）", expanded=True):
        for index, request in enumerate(requests, 1):
            if index > 1:
                st.divider()
            function = request.get("function") or {}
            st.text(function.get("name", "未知工具"))
            execution = executions.pop(request.get("id"), None)
            if execution is None:
                st.caption("未执行")
                st.error(run.reply.content)
            else:
                state = EXECUTION_STATES.get(execution.status, execution.status)
                executed = "已进入 Python 函数" if execution.executed else "未进入 Python 函数"
                st.caption(f"{state} · {executed} · {execution.seconds * 1000:.2f} ms")
                if execution.error:
                    st.error(execution.error)
            if execution is not None and execution.result is not None:
                show_tool_result(execution.result)
            st.caption("输入参数")
            raw_arguments = function.get("arguments", "")
            try:
                arguments = json.loads(raw_arguments)
            except (TypeError, ValueError):
                st.code(raw_arguments, language="text")
            else:
                st.json(arguments, expanded=False)
            if execution is not None and execution.result is not None:
                st.caption("完整 Python 返回值")
                st.json(execution.result, expanded=False)


def show_answer(reply: Reply, evidence: Answer | None = None):
    st.markdown(reply.content)
    show_reply_details(reply)
    if evidence is not None:
        if evidence.tool_run is not None:
            show_tool_run(evidence.tool_run)
        show_evidence(evidence)


def show_home(input_key: str, disabled: bool):
    st.markdown("对照知识来源，计算分割与分类指标，检查张量形状。")
    st.subheader("典型科研问题")
    st.caption("选择示例填入输入框，确认后发送。")
    for offset in (0, 2):
        for column, (label, question) in zip(st.columns(2), EXAMPLES[offset:offset + 2], strict=True):
            column.button(label, help=question, width="stretch", disabled=disabled,
                          on_click=st.session_state.__setitem__, args=(input_key, question))


def api_connection(settings: Settings) -> dict:
    identity = sha256("\0".join((settings.base_url, settings.model, settings.api_key)).encode()).hexdigest()
    connection = st.session_state.get("api_connection")
    if connection is None or connection["identity"] != identity:
        connection = {"identity": identity, "verified": False, "failed": False}
        st.session_state["api_connection"] = connection
    return connection


def show_connection_status(slot, connection: dict):
    verification = "本会话连接已验证" if connection["verified"] else "尚未验证连接"
    failure = " · 最近一轮未完成" if connection["failed"] else ""
    slot.caption(f"API 已配置 · {verification}{failure}")


st.set_page_config(page_title="MedVision Agent", page_icon="🩻")
server_values = cloud_settings()
require_access(server_values.get("APP_ACCESS_PASSWORD"))
try:
    budget = configured_budget(server_values)
except ValueError as error:
    st.error(str(error))
    st.stop()
st.html("""<style>
[data-testid="stMainBlockContainer"] { max-width: 56rem; padding-top: 2.75rem; }
[data-testid="stMainBlockContainer"] h1 { font-size: 2rem; letter-spacing: -0.025em; }
[data-testid="stMainBlockContainer"] h2 { font-size: 1.3rem; }
[data-testid="stSidebar"] h3 { font-size: 1.05rem; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { overflow-wrap: anywhere; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1 { font-size: 1.35rem; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2 { font-size: 1.2rem; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 { font-size: 1.08rem; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] :is(p, li) { line-height: 1.65; }
</style>""")
st.title("MedVision Agent")
st.caption("医学图像科研助手")

mode = st.sidebar.radio("运行模式", tuple(HISTORY_KEYS), index=2)
rag_config = RagConfig(enabled=mode != BASE_MODE)
tool_config = ToolConfig() if mode == TOOL_MODE else None
history_key = HISTORY_KEYS[mode]
input_key = f"question_{history_key}"
history = st.session_state.setdefault(history_key, [])
if st.sidebar.button("清空对话", help="仅清空当前模式的会话"):
    history.clear()

st.sidebar.subheader("知识库")
try:
    retriever = Retriever.open()
except (OSError, ValueError):
    retriever = None
    st.sidebar.warning("知识库索引暂不可用。")
else:
    document_count = len({chunk["filename"] for chunk in retriever.chunks})
    st.sidebar.write(f"{document_count} 篇文档 · {len(retriever.chunks)} 个片段")
    st.sidebar.write(f"词表规模 {len(retriever.vectorizer.terms):,}")
st.sidebar.caption(f"TF-IDF + 余弦相似度 · Top-K {rag_config.k} · 阈值 {rag_config.min_score:g}")
st.sidebar.write(f"{len(REGISTRY)} 个科研工具")
st.sidebar.subheader("模型与连接")

try:
    settings = Settings.from_env_file(cloud_values=server_values)
except ChatError as error:
    settings = None
    st.sidebar.caption("API 未配置")
    st.error(str(error))
else:
    st.sidebar.caption(f"模型 · {settings.model}")
    try:
        host = urlsplit(settings.base_url).hostname
    except ValueError:
        host = None
    if host:
        st.sidebar.caption(f"端点主机 · {host}")
    connection = api_connection(settings)
    connection_slot = st.sidebar.empty()
    show_connection_status(connection_slot, connection)

budget_slot = st.sidebar.empty()


def show_budget():
    remaining_calls, remaining_tokens = budget.snapshot()
    budget_slot.caption(f"进程剩余预算 · {remaining_calls} 次 API · {remaining_tokens:,} tokens")


show_budget()
knowledge_unavailable = rag_config.enabled and retriever is None
input_disabled = settings is None or knowledge_unavailable
if knowledge_unavailable:
    st.warning("知识库暂不可用，可切换至 V1.0 基础问答。")
prompt = st.chat_input("输入医学图像科研问题", key=input_key, max_chars=2000, disabled=input_disabled)
if not history and not prompt:
    show_home(input_key, input_disabled)

for message in history:
    with st.chat_message(message["role"]):
        if "reply" in message:
            show_answer(message["reply"], message.get("evidence"))
        else:
            st.markdown(message["content"])

if not input_disabled and prompt and (question := prompt.strip()):
    request_history = [{key: item[key] for key in ("role", "content")}
                       for item in history if item.get("include_in_context", True)]
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        evidence = None
        try:
            with st.spinner("正在请求模型…"), limit_api_requests(budget):
                if rag_config.enabled:
                    evidence = answer_question(settings, question, request_history, config=rag_config,
                                               retriever=retriever, tool_config=tool_config)
                    reply = evidence.reply
                else:
                    reply = ask(settings, request_history, question)
        except ChatError as error:
            connection["failed"] = True
            st.error(str(error))
        else:
            run = evidence.tool_run if evidence is not None else None
            if run is None or any(round_.status == "ok" for round_ in run.api_rounds):
                connection["verified"] = True
            failed = run is not None and run.status in {"api_error", "protocol_error", "limit_reached"}
            connection["failed"] = failed
            show_answer(reply, evidence)
            history.extend([
                {"role": "user", "content": question, "include_in_context": not failed},
                {"role": "assistant", "content": reply.content, "reply": reply, "evidence": evidence,
                 "include_in_context": not failed},
            ])
        show_connection_status(connection_slot, connection)
        show_budget()
