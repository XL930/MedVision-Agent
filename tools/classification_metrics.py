"""Calculate binary classification metrics from confusion counts."""

from ._metrics import ratio, run_metric_cli, validate_counts


def classification_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    counts = validate_counts(tp=tp, fp=fp, fn=fn, tn=tn)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    return {
        "counts": counts,
        "confusion_matrix": {
            "labels": ["negative", "positive"],
            "rows": "actual",
            "columns": "predicted",
            "values": [[tn, fp], [fn, tp]],
        },
        "metrics": {
            "accuracy": ratio(tp + tn, tp + fp + fn + tn),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "specificity": ratio(tn, tn + fp),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        },
    }


if __name__ == "__main__":
    run_metric_cli(classification_metrics, __doc__, "tp", "fp", "fn", "tn")
