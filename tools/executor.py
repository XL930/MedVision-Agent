"""Decode and validate model input before dispatching to an allowlisted function."""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

from .registry import REGISTRY


MAX_ARGUMENT_CHARS = 4096
NUMBERS = re.compile(r"(?<![\d.])[-+]?[0-9]+(?![\d.])")
SHAPES = re.compile(r"[\[(]([0-9,\s×x]+)[\])]")
COUNT_NAMES = {"tp": "TP|真阳性|真正例", "fp": "FP|假阳性|假正例",
               "fn": "FN|假阴性|假负例", "tn": "TN|真阴性|真负例"}


@dataclass(frozen=True)
class ToolExecution:
    call_id: str
    name: str
    arguments: dict | None
    status: str
    executed: bool
    seconds: float
    result: dict | None = None
    error: str | None = None
    raw_arguments: str | None = None


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("工具参数不能包含重复字段。")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("工具参数不能包含 NaN 或无穷大。")


def _validate_value(value, schema, field):
    kind = schema["type"]
    if kind == "integer":
        if type(value) is not int or value < schema["minimum"]:
            raise ValueError(f"{field} 必须为不小于 {schema['minimum']} 的整数。")
    elif kind == "string":
        if not isinstance(value, str) or value not in schema["enum"]:
            raise ValueError(f"{field} 必须是允许的选项之一。")
    elif kind == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError(f"{field} 必须为有效的维度列表。")
        for index, item in enumerate(value):
            _validate_value(item, schema["items"], f"{field}[{index}]")


def _validate_parameters(arguments, schema):
    properties = schema["properties"]
    unexpected = arguments.keys() - properties.keys()
    if unexpected:
        raise ValueError("工具收到未注册的参数。")
    missing = set(schema["required"]) - arguments.keys()
    if missing:
        raise ValueError("缺少参数：" + "、".join(sorted(missing)) + "。")
    for key, value in arguments.items():
        _validate_value(value, properties[key], key)


def _confirm_user_values(arguments, question):
    """Check explicit numbers against the current user turn, never RAG examples."""
    normalized = unicodedata.normalize("NFKC", question)
    numbers = Counter(int(item) for item in NUMBERS.findall(normalized))
    if "tp" in arguments:
        if Counter(arguments.values()) - numbers:
            raise ValueError("有计数无法在用户问题中确认，请明确给出各项计数。")
        for key, value in arguments.items():
            names = COUNT_NAMES[key]
            explicit = re.search(rf"(?<![A-Za-z])(?:{names})\s*(?:=|:|为|是)?\s*"
                                 r"([+-]?[0-9]+)(?![\d.])", normalized, re.IGNORECASE)
            if explicit and int(explicit[1]) != value:
                raise ValueError(f"{key.upper()} 与用户明确给出的计数不一致。")
    else:
        shapes = Counter(tuple(map(int, re.findall(r"[0-9]+", match))) for match in SHAPES.findall(normalized))
        if Counter(tuple(arguments[key]) for key in ("logits_shape", "labels_shape")) - shapes:
            raise ValueError("请在本轮分别明确给出 logits 和标签形状，例如 [4,4]。")
        kind = arguments["label_format"]
        pattern = ("概率|软标签|probabilit|soft[- ]?label" if kind == "probabilities" else
                   r"索引|硬标签|整数标签|int64|torch\.long|class[- ]?index|indices")
        if not re.search(pattern, normalized, re.IGNORECASE):
            raise ValueError("请明确标签格式是整数类别索引还是浮点概率。")
        for key in ("expected_batch_size", "expected_num_classes"):
            if key in arguments and arguments[key] not in numbers:
                raise ValueError(f"{key} 无法在用户问题中确认。")


def execute_tool(call_id: str, name: str, raw_arguments: str, *,
                 user_question: str | None = None) -> ToolExecution:
    started = perf_counter()
    arguments = None
    bounded_raw = raw_arguments if isinstance(raw_arguments, str) and len(raw_arguments) <= MAX_ARGUMENT_CHARS else None

    def finish(status, executed=False, result=None, error=None):
        return ToolExecution(call_id, name, arguments, status, executed,
                             perf_counter() - started, result, error, bounded_raw)

    # Unknown names are never resolved through imports or dynamic attributes.
    spec = REGISTRY.get(name)
    if spec is None:
        return finish("unknown_tool", error="未注册的科研工具。")
    if bounded_raw is None:
        return finish("invalid_arguments", error="工具参数不是有效长度的 JSON 文本。")
    try:
        parsed = json.loads(bounded_raw, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
        if not isinstance(parsed, dict):
            raise ValueError("工具参数必须是 JSON 对象。")
        arguments = parsed
        _validate_parameters(arguments, spec.parameters)
        if user_question is not None:
            _confirm_user_values(arguments, user_question)
    except (json.JSONDecodeError, RecursionError):
        return finish("invalid_arguments", error="工具参数不是有效的 JSON 对象。")
    except ValueError as error:
        return finish("invalid_arguments", error=str(error))

    try:
        return finish("ok", executed=True, result=spec.function(**arguments))
    except Exception:
        return finish("execution_error", executed=True, error="本地科研工具执行失败。")
