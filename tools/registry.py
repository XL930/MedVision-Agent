"""The complete allowlist for model-initiated local research tools."""

from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable

from .classification_metrics import classification_metrics
from .segmentation_metrics import segmentation_metrics
from .tensor_checker import check_tensor_shapes


@dataclass(frozen=True)
class Tool:
    function: Callable[..., dict]
    description: str
    parameters: dict


def _object(properties, required):
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def _counts(*names):
    return _object({name: {"type": "integer", "minimum": 0, "description": name.upper()}
                    for name in names}, list(names))


SHAPE = {"type": "array", "items": {"type": "integer", "minimum": 1},
         "minItems": 1, "maxItems": 8}

REGISTRY = MappingProxyType({
    "segmentation_metrics": Tool(
        segmentation_metrics, "使用用户明确提供的 TP、FP、FN 计算二值前景 Dice 和 IoU。",
        _counts("tp", "fp", "fn"),
    ),
    "classification_metrics": Tool(
        classification_metrics, "使用用户明确提供的 TP、FP、FN、TN 计算二分类指标和混淆矩阵。",
        _counts("tp", "fp", "fn", "tn"),
    ),
    "check_tensor_shapes": Tool(
        check_tensor_shapes, "检查用户提供的 logits 与标签形状。只检查形状，不运行 PyTorch。",
        _object({
            "logits_shape": SHAPE,
            "labels_shape": SHAPE,
            "task": {"type": "string", "enum": ["classification", "segmentation"]},
            "label_format": {"type": "string", "enum": ["indices", "probabilities"]},
            "expected_batch_size": {"type": "integer", "minimum": 1},
            "expected_num_classes": {"type": "integer", "minimum": 2},
        }, ["logits_shape", "labels_shape", "task", "label_format"]),
    ),
})


def tool_definitions() -> list[dict]:
    return [
        {"type": "function", "function": {"name": name, "description": spec.description,
                                         "parameters": deepcopy(spec.parameters)}}
        for name, spec in REGISTRY.items()
    ]
