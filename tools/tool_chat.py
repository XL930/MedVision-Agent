"""Bounded DeepSeek Chat Completions loop for local research functions."""

from dataclasses import asdict, dataclass
from time import perf_counter

from rag.context_builder import json_data

from .chat import ChatError, Reply, Settings, build_messages, request_completion
from .executor import ToolExecution, execute_tool
from .registry import tool_definitions


@dataclass(frozen=True)
class ToolConfig:
    max_tool_calls: int = 2
    max_api_requests: int = 3

    def __post_init__(self):
        for value, upper in ((self.max_tool_calls, 2), (self.max_api_requests, 3)):
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"Tool and API limits must be integers between 1 and {upper}.")


@dataclass(frozen=True)
class ApiRound:
    number: int
    tool_choice: str
    status: str
    seconds: float
    model: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    requested_tools: tuple[dict, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class ToolRun:
    reply: Reply
    status: str
    executions: tuple[ToolExecution, ...]
    api_rounds: tuple[ApiRound, ...]
    raw_content: str | None = None


def run_tool_chat(settings: Settings, history, message: str, *,
                  user_question: str, system_prompt: str, max_tokens: int,
                  config: ToolConfig) -> ToolRun:
    messages = build_messages(history, message, system_prompt)
    schemas = tool_definitions()
    rounds = []
    executions = []

    def finish(content, status, finish_reason, raw_content=None):
        def total(key):
            values = [getattr(round_, key) for round_ in rounds]
            return sum(values) if values and all(value is not None for value in values) else None

        model = next((round_.model for round_ in reversed(rounds) if round_.model), settings.model)
        reply = Reply(content, model, sum(round_.seconds for round_ in rounds),
                      total("input_tokens"), total("output_tokens"), total("total_tokens"), finish_reason)
        return ToolRun(reply, status, tuple(executions), tuple(rounds), raw_content)

    for number in range(1, config.max_api_requests + 1):
        remaining = config.max_tool_calls - len(executions)
        tool_choice = "auto" if remaining and number < config.max_api_requests else "none"
        started = perf_counter()
        try:
            response, seconds = request_completion(settings, messages, max_tokens,
                                                   tools=schemas, tool_choice=tool_choice)
        except ChatError as error:
            rounds.append(ApiRound(number, tool_choice, "api_error", perf_counter() - started,
                                   error=str(error)))
            return finish(str(error), "api_error", "api_error")

        choice = next(iter(response.choices), None)
        usage = response.usage
        calls = tuple(call.model_dump(exclude_none=True) for call in
                      (choice.message.tool_calls or ())) if choice else ()
        metadata = {
            "model": response.model, "finish_reason": choice.finish_reason if choice else None,
            "input_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": usage.completion_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
            "requested_tools": calls,
        }
        rounds.append(ApiRound(number, tool_choice, "ok" if choice else "protocol_error",
                               seconds, **metadata))
        if not choice:
            return finish("API 未返回可处理的回答。", "protocol_error", "protocol_error")

        content = (choice.message.content or "").strip()
        if not calls:
            if executions and not any(item.status == "ok" for item in executions):
                invalid = [item.error for item in executions if item.status == "invalid_arguments"]
                if invalid:
                    details = " ".join(dict.fromkeys(invalid))
                    return finish(f"请补充或更正输入后再计算。{details}", "needs_input",
                                  choice.finish_reason, content)
                return finish("本轮工具未成功执行，未生成可核验的工具结果。", "tool_error",
                              choice.finish_reason, content)
            if not content:
                return finish("API 未返回可显示的回答。", "protocol_error", choice.finish_reason)
            return finish(content, "ok", choice.finish_reason, content)

        if tool_choice == "none" or len(calls) > remaining:
            return finish("模型请求超过本轮工具调用上限，未执行该批工具。",
                          "limit_reached", "tool_limit", content)
        ids = [call.get("id") for call in calls]
        previous_ids = {item.call_id for item in executions}
        if (any(not call_id or call_id in previous_ids for call_id in ids) or len(set(ids)) != len(ids)
                or any(call.get("type") != "function" or not call.get("function") for call in calls)):
            return finish("API 返回不符合协议的工具请求，已停止执行。", "protocol_error",
                          "protocol_error", content)

        messages.append({"role": "assistant", "content": choice.message.content,
                         "tool_calls": list(calls)})
        for call in calls:
            function = call["function"]
            execution = execute_tool(call["id"], function["name"], function["arguments"],
                                     user_question=user_question)
            executions.append(execution)
            payload = asdict(execution)
            payload.pop("raw_arguments")
            messages.append({"role": "tool", "tool_call_id": execution.call_id,
                             "content": json_data(payload)})

    return finish("已达到本轮 API 请求上限。", "limit_reached", "tool_limit")
