import json
import unittest

import numpy as np

from tools.classification_metrics import classification_metrics
from tools.segmentation_metrics import segmentation_metrics
from tools.tensor_checker import check_tensor_shapes


class MetricTests(unittest.TestCase):
    def test_requested_segmentation_example(self):
        result = segmentation_metrics(tp=800, fp=100, fn=200)
        self.assertEqual(result["counts"], {"tp": 800, "fp": 100, "fn": 200})
        dice = result["metrics"]["dice"]
        iou = result["metrics"]["iou"]
        self.assertEqual(dice["status"], "ok")
        self.assertEqual((dice["numerator"], dice["denominator"]), (1600, 1900))
        self.assertEqual((iou["numerator"], iou["denominator"]), (800, 1100))
        self.assertAlmostEqual(dice["value"], 16 / 19)
        self.assertAlmostEqual(iou["value"], 8 / 11)

    def test_binary_metrics_and_matrix_order(self):
        result = classification_metrics(tp=80, fp=10, fn=20, tn=90)
        matrix = result["confusion_matrix"]
        self.assertEqual(matrix["labels"], ["negative", "positive"])
        self.assertEqual((matrix["rows"], matrix["columns"]), ("actual", "predicted"))
        self.assertEqual(matrix["values"], [[90, 10], [20, 80]])
        for metric, expected in {"accuracy": 0.85, "precision": 8 / 9, "recall": 0.8,
                                 "specificity": 0.9, "f1": 16 / 19}.items():
            with self.subTest(metric=metric):
                self.assertAlmostEqual(result["metrics"][metric]["value"], expected)

    def test_zeros_are_undefined_only_when_denominator_is_zero(self):
        all_empty = (segmentation_metrics(0, 0, 0), classification_metrics(0, 0, 0, 0))
        for result in all_empty:
            for metric in result["metrics"].values():
                self.assertEqual(metric, {"numerator": 0, "denominator": 0, "value": None,
                                         "status": "undefined", "reason": "zero_denominator"})
        metrics = classification_metrics(0, 0, 3, 7)["metrics"]
        self.assertIsNone(metrics["precision"]["value"])
        self.assertEqual(metrics["recall"]["value"], 0)
        self.assertEqual(metrics["f1"]["status"], "ok")
        self.assertEqual(metrics["f1"]["value"], 0)
        self.assertEqual(metrics["specificity"]["value"], 1)
        self.assertEqual(segmentation_metrics(0, 1, 2)["metrics"]["dice"]["value"], 0)

    def test_negative_non_integer_and_missing_counts(self):
        for calculator, valid in ((segmentation_metrics, (1, 2, 3)),
                                  (classification_metrics, (1, 2, 3, 4))):
            with self.subTest(tool=calculator.__name__), self.assertRaises(TypeError):
                calculator()
            for index in range(len(valid)):
                with self.subTest(tool=calculator.__name__, index=index), self.assertRaises(ValueError):
                    calculator(*valid[:index], -1, *valid[index + 1:])
            for value in (True, 1.0, float("nan"), "1", None, [], np.bool_(True)):
                with self.subTest(tool=calculator.__name__, value=value), self.assertRaises(TypeError):
                    calculator(value, *valid[1:])

    def test_numpy_counts_are_json_serializable(self):
        result = segmentation_metrics(np.int64(4), np.uint32(1), np.int32(2))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False))["counts"],
                         {"tp": 4, "fp": 1, "fn": 2})


class TensorShapeTests(unittest.TestCase):
    def test_segmentation_index_labels(self):
        result = check_tensor_shapes((4, 4, 256, 256), [4, 256, 256], task="segmentation",
                                     expected_batch_size=4, expected_num_classes=4)
        self.assertTrue(result["valid"])
        self.assertEqual(result["scope"], "shape_only")
        self.assertEqual(result["spatial_shape"], [256, 256])
        self.assertEqual(result["expected_labels_shape"], [4, 256, 256])
        self.assertEqual((result["batch_size"], result["num_classes"]), (4, 4))

    def test_classification_and_probability_layouts(self):
        for task, label_format, logits, targets in (
            ("classification", "indices", [4, 3], [4]),
            ("classification", "probabilities", [4, 3], [4, 3]),
            ("segmentation", "probabilities", [4, 3, 64, 32], [4, 3, 64, 32]),
        ):
            with self.subTest(task=task, format=label_format):
                result = check_tensor_shapes(logits, targets, task=task, label_format=label_format)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["expected_labels_shape"], targets)

    def test_batch_classes_spatial_dimensions_and_expected_sizes(self):
        result = check_tensor_shapes([4, 3, 64, 32], [2, 5, 32, 64], task="segmentation",
                                     label_format="probabilities", expected_batch_size=8,
                                     expected_num_classes=4)
        self.assertFalse(result["valid"])
        self.assertEqual(result["status"], "shape_mismatch")
        issues = {issue["code"]: issue for issue in result["issues"]}
        self.assertEqual(set(issues), {"expected_batch_size", "expected_num_classes",
                                       "batch_mismatch", "class_mismatch", "spatial_mismatch"})
        self.assertEqual(issues["spatial_mismatch"]["actual"], [32, 64])

    def test_rank_mismatch_and_single_logit_outside_scope(self):
        result = check_tensor_shapes([4, 3], [4, 1, 64, 32], task="segmentation")
        self.assertEqual({issue["code"] for issue in result["issues"]}, {"logits_rank", "labels_rank"})
        result = check_tensor_shapes([4, 1], [4], task="classification")
        self.assertEqual(result["issues"][0]["code"], "logits_class_count")

    def test_invalid_or_empty_shape_and_option_values(self):
        for value in (None, "4,4", [4, "4"], [True, 4], [4, 2.0]):
            with self.subTest(shape=value), self.assertRaises(TypeError):
                check_tensor_shapes(value, [4], task="classification")
        for value in ([], [4, 0], [-2, 4]):
            with self.subTest(shape=value), self.assertRaises(ValueError):
                check_tensor_shapes([4, 4], value, task="classification")
        for options in ({"task": "regression"}, {"task": "classification", "label_format": "auto"},
                        {"task": "classification", "expected_num_classes": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                check_tensor_shapes([4, 4], [4], **options)
