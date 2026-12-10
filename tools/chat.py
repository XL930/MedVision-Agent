import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from .cloud_budget import BudgetExceeded, active_budget

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
SYSTEM_PROMPT_FILE = ENV_FILE.parent / "prompts" / "system_prompt_v1.md"
MAX_OUTPUT_TOKENS = 2048


class ChatError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    base_url: str
    model: str

    @classmethod
    def from_env_file(cls, path: Path = ENV_FILE, *, cloud_values: dict | None = None):
        values = dotenv_values(path, encoding="utf-8-sig", interpolate=False) if path.is_file() else {}
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
            if name in os.environ:
                values[name] = os.environ[name]
        if cloud_values:
            values.update({name: cloud_values[name] for name in
                           ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL") if name in cloud_values})
        if any(values.get(name) is not None and not isinstance(values[name], str)
               for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")):
            raise ChatError("模型 API 配置项必须是字符串。")
        api_key = (values.get("OPENAI_API_KEY") or "").strip()
        if not api_key:
            raise ChatError("请在服务端 Secrets 或环境变量中配置 OPENAI_API_KEY。")
        return cls(
            api_key,
            (values.get("OPENAI_BASE_URL") or "").strip().rstrip("/") or DEFAULT_BASE_URL,
            (values.get("OPENAI_MODEL") or "").strip() or DEFAULT_MODEL,
        )


@dataclass(frozen=True)
class Reply:
    content: str
    model: str
    seconds: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    finish_reason: str


def build_messages(history, question: str, additional_system_prompt: str | None = None) -> list[dict]:
    try:
        system_prompt = SYSTEM_PROMPT_FILE.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        raise ChatError("无法读取系统提示词文件 prompts/system_prompt_v1.md。") from None
    if not system_prompt.strip():
        raise ChatError("系统提示词文件为空。")
    if additional_system_prompt:
        system_prompt += "\n\n" + additional_system_prompt

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend({"role": item["role"], "content": item["content"]} for item in history)
    messages.append({"role": "user", "content": question})
    return messages


def request_completion(settings: Settings, messages: list[dict], max_tokens: int, **options):
    if settings.base_url == DEFAULT_BASE_URL:
        options["extra_body"] = {"thinking": {"type": "disabled"}}
    budget = active_budget.get()
    reserved = None
    usage = None
    if budget is not None:
        try:
            reserved = budget.reserve(messages, max_tokens, {"model": settings.model, **options})
        except BudgetExceeded as error:
            raise ChatError(str(error)) from None
    started = perf_counter()
    try:
        with OpenAI(
            api_key=settings.api_key, base_url=settings.base_url, timeout=30, max_retries=0
        ) as client:
            response = client.chat.completions.create(
                model=settings.model, messages=messages, max_tokens=max_tokens, **options
            )
            usage = response.usage
    except APITimeoutError:
        raise ChatError("API 请求超时。请检查连接后手动重试。") from None
    except APIConnectionError:
        raise ChatError("无法连接 API。请检查网络、代理和 OPENAI_BASE_URL。") from None
    except APIStatusError as error:
        details = {
            400: "请检查请求参数和模型名称。",
            401: "请检查 API Key 是否有效。",
            402: "请检查账户余额。",
            403: "请检查 API Key 的访问权限。",
            404: "请检查接口地址和模型名称。",
            429: "请求受到限流，请稍后手动重试。",
        }
        raise ChatError(
            f"API 返回 HTTP {error.status_code}。{details.get(error.status_code, '请稍后手动重试。')}"
        ) from None
    except ValueError:
        raise ChatError("API 配置或响应格式无效。请检查接口地址。") from None
    finally:
        if reserved is not None:
            budget.settle(reserved, usage)

    return response, perf_counter() - started


def ask(settings: Settings, history, question: str, *, max_tokens: int = MAX_OUTPUT_TOKENS,
        additional_system_prompt: str | None = None) -> Reply:
    messages = build_messages(history, question, additional_system_prompt)
    response, seconds = request_completion(settings, messages, max_tokens)
    if not response.choices or not response.choices[0].message.content:
        raise ChatError("API 未返回可显示的回答。")
    choice = response.choices[0]
    usage = response.usage
    return Reply(
        choice.message.content.strip(),
        response.model,
        seconds,
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None,
        usage.total_tokens if usage else None,
        choice.finish_reason,
    )
