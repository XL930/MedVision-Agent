"""Check declared multiclass tensor shapes without creating or inspecting tensors."""

import argparse
import json
from collections.abc import Sequence
from numbers import Integral


TASK_RANKS = {"classification": 2, "segmentation": 4}
LABEL_FORMATS = ("indices", "probabilities")


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _shape(value, name: str) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of dimensions")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return [_positive_integer(size, f"{name}[{axis}]") for axis, size in enumerate(value)]


def check_tensor_shapes(logits_shape: Sequence[int], labels_shape: Sequence[int], *,
                        task: str, label_format: str = "indices",
                        expected_batch_size: int | None = None,
                        expected_num_classes: int | None = None) -> dict:
    """Validate ranks and dimensions according to the declared task and label format."""
    if not isinstance(task, str) or task not in TASK_RANKS:
        raise ValueError("task must be classification or segmentation")
    if not isinstance(label_format, str) or label_format not in LABEL_FORMATS:
        raise ValueError("label_format must be indices or probabilities")
    logits = _shape(logits_shape, "logits_shape")
    labels = _shape(labels_shape, "labels_shape")
    if expected_batch_size is not None:
        expected_batch_size = _positive_integer(expected_batch_size, "expected_batch_size")
    if expected_num_classes is not None:
        expected_num_classes = _positive_integer(expected_num_classes, "expected_num_classes")
        if expected_num_classes < 2:
            raise ValueError("expected_num_classes must be at least 2")

    rank = TASK_RANKS[task]
    indices = label_format == "indices"
    label_rank = rank - 1 if indices else rank
    issues = []
    expected_labels = None
    batch_size = num_classes = spatial_shape = None

    if len(logits) != rank:
        issues.append({"code": "logits_rank", "expected": rank, "actual": len(logits)})
    else:
        batch_size, num_classes, *spatial_shape = logits
        expected_labels = [batch_size, *spatial_shape] if indices else logits.copy()
        if num_classes < 2:
            issues.append({"code": "logits_class_count", "minimum": 2, "actual": num_classes})
        if expected_batch_size is not None and batch_size != expected_batch_size:
            issues.append({"code": "expected_batch_size", "expected": expected_batch_size,
                           "actual": batch_size})
        if expected_num_classes is not None and num_classes != expected_num_classes:
            issues.append({"code": "expected_num_classes", "expected": expected_num_classes,
                           "actual": num_classes})

    if len(labels) != label_rank:
        issues.append({"code": "labels_rank", "expected": label_rank, "actual": len(labels)})
    elif expected_labels is not None:
        if labels[0] != batch_size:
            issues.append({"code": "batch_mismatch", "expected": batch_size, "actual": labels[0]})
        if not indices and labels[1] != num_classes:
            issues.append({"code": "class_mismatch", "expected": num_classes, "actual": labels[1]})
        label_spatial = labels[1:] if indices else labels[2:]
        if label_spatial != spatial_shape:
            issues.append({"code": "spatial_mismatch", "expected": spatial_shape,
                           "actual": label_spatial})

    return {
        "status": "shape_mismatch" if issues else "ok",
        "valid": not issues,
        "scope": "shape_only",
        "task": task,
        "label_format": label_format,
        "logits_shape": logits,
        "labels_shape": labels,
        "expected_labels_shape": expected_labels,
        "batch_size": batch_size,
        "num_classes": num_classes,
        "spatial_shape": spatial_shape,
        "issues": issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_RANKS, required=True)
    parser.add_argument("--label-format", choices=LABEL_FORMATS, default="indices")
    parser.add_argument("--logits-shape", nargs="+", type=int, required=True)
    parser.add_argument("--labels-shape", nargs="+", type=int, required=True)
    parser.add_argument("--expected-batch-size", type=int)
    parser.add_argument("--expected-num-classes", type=int)
    try:
        result = check_tensor_shapes(**vars(parser.parse_args()))
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
