"""MedVision question answering with an opt-in local knowledge base."""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

from rag.context_builder import DEFAULT_CONTEXT_CHARS, Reference, build_context, json_data
from rag.retriever import DEFAULT_K, DEFAULT_MIN_SCORE, Retriever
from tools.chat import MAX_OUTPUT_TOKENS, ChatError, Reply, Settings, ask
from tools.tool_chat import ToolConfig, ToolRun, run_tool_chat


RAG_PROMPT_FILE = Path(__file__).with_name("prompts") / "rag_prompt.md"
TOOL_PROMPT_FILE = RAG_PROMPT_FILE.with_name("tool_prompt.md")
NO_RESULTS = "未检索到相关知识库资料。"
NO_CONTEXT = "已检索到资料，但当前上下文预算未能纳入可引用片段。"
CITATION = re.compile(r"\[S[0-9]+\]", re.IGNORECASE)


@dataclass(frozen=True)
class RagConfig:
    enabled: bool = False
    k: int = DEFAULT_K
    min_score: float = DEFAULT_MIN_SCORE
    context_chars: int = DEFAULT_CONTEXT_CHARS


@dataclass(frozen=True)
class Answer:
    reply: Reply
    rag_enabled: bool = False
    retrieved_chunks: tuple[dict, ...] = ()
    context_sources: tuple[Reference, ...] = ()
    citations: tuple[Reference, ...] = ()
    invalid_citations: tuple[str, ...] = ()
    retrieval_seconds: float | None = None
    raw_content: str | None = None
    tool_run: ToolRun | None = None


def _read_prompt(path: Path) -> str:
    try:
        prompt = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise ChatError(f"无法读取系统提示词文件 prompts/{path.name}。") from None
    if not prompt.strip():
        raise ChatError(f"系统提示词文件 prompts/{path.name} 为空。")
    return prompt


def _verify_citations(content: str, references: tuple[Reference, ...]):
    by_label = {reference.label: reference for reference in references}
    cited = {}
    invalid = {}

    def substitute(match):
        label = match[0].upper()
        if label in by_label:
            cited[label] = by_label[label]
            return label
        invalid[label] = None
        return "〔未验证引用〕" if references else ""

    answer = CITATION.sub(substitute, content).strip()
    return answer, tuple(cited.values()), tuple(invalid)


def answer_question(settings: Settings, question: str, history=(), *, config: RagConfig = RagConfig(),
                    retriever: Retriever | None = None, max_tokens: int = MAX_OUTPUT_TOKENS,
                    tool_config: ToolConfig | None = None) -> Answer:
    if not config.enabled and tool_config is None:
        return Answer(ask(settings, history, question, max_tokens=max_tokens))

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    prompt = _read_prompt(RAG_PROMPT_FILE)
    started = perf_counter()
    if retriever is None:
        retriever = Retriever.open()
    hits = tuple(retriever.search(question, k=config.k, min_score=config.min_score))
    retrieval_seconds = perf_counter() - started
    references, reference_json = build_context(hits, max_chars=config.context_chars)
    message = '{"question":' + json_data(question) + ',"references":' + reference_json + '}'
    tool_run = None
    if tool_config is None:
        reply = ask(settings, history, message, max_tokens=max_tokens, additional_system_prompt=prompt)
    else:
        prompt += "\n\n" + _read_prompt(TOOL_PROMPT_FILE)
        tool_run = run_tool_chat(settings, history, message, user_question=question,
                                 system_prompt=prompt, max_tokens=max_tokens, config=tool_config)
        reply = tool_run.reply
    content, citations, invalid = _verify_citations(reply.content, references)
    if not references:
        notice = NO_CONTEXT if hits else NO_RESULTS
        if not content.startswith(notice):
            content = f"{notice}\n\n{content}".strip()
    return Answer(replace(reply, content=content), True, hits, references, citations, invalid,
                  retrieval_seconds, raw_content=tool_run.raw_content if tool_run else reply.content,
                  tool_run=tool_run)
