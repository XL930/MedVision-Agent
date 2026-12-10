"""Calculate foreground Dice and IoU from binary segmentation counts."""

from ._metrics import ratio, run_metric_cli, validate_counts


def segmentation_metrics(tp: int, fp: int, fn: int) -> dict:
    counts = validate_counts(tp=tp, fp=fp, fn=fn)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {
        "counts": counts,
        "metrics": {
            "dice": ratio(2 * tp, 2 * tp + fp + fn),
            "iou": ratio(tp, tp + fp + fn),
        },
    }


if __name__ == "__main__":
    run_metric_cli(segmentation_metrics, __doc__, "tp", "fp", "fn")
