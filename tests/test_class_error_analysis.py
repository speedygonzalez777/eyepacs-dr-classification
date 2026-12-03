import unittest

import numpy as np
from torch import nn

from scripts.analyze_class_errors import (
    binary_errors_by_grade,
    configured_binary_threshold,
    create_run_model,
    grade_class_metrics,
    select_threshold_for_sensitivity,
)


class ClassErrorAnalysisTests(unittest.TestCase):
    def test_binary_errors_are_grouped_by_original_grade(self):
        grades = np.array([0, 0, 1, 1, 2, 3])
        predictions = np.array([0, 1, 0, 1, 1, 0])

        result = binary_errors_by_grade(grades, predictions).set_index("eyepacs_grade")

        self.assertEqual(result.loc[0, "binary_errors"], 1)
        self.assertEqual(result.loc[0, "false_positives"], 1)
        self.assertEqual(result.loc[1, "binary_errors"], 1)
        self.assertEqual(result.loc[1, "false_negatives"], 1)
        self.assertEqual(result.loc[2, "error_rate"], 0.0)
        self.assertEqual(result.loc[4, "samples"], 0)
        self.assertTrue(np.isnan(result.loc[4, "error_rate"]))

    def test_grade_metrics_report_direction_of_five_class_errors(self):
        true = np.array([0, 1, 1, 2, 4])
        predicted = np.array([0, 2, 1, 1, 3])

        matrix, metrics = grade_class_metrics(true, predicted)
        by_grade = metrics.set_index("eyepacs_grade")

        self.assertEqual(matrix[1, 2], 1)
        self.assertEqual(matrix[2, 1], 1)
        self.assertEqual(by_grade.loc[1, "errors"], 1)
        self.assertEqual(by_grade.loc[1, "recall"], 0.5)
        self.assertEqual(by_grade.loc[4, "error_rate"], 1.0)

    def test_error_helpers_reject_misaligned_inputs(self):
        with self.assertRaisesRegex(ValueError, "equal size"):
            binary_errors_by_grade(np.array([0, 1]), np.array([0]))

    def test_threshold_selection_maximizes_specificity_at_sensitivity_target(self):
        labels = np.array([0, 0, 1, 1, 1, 1])
        probabilities = np.array([0.05, 0.4, 0.4, 0.6, 0.8, 0.9])

        sweep, selected = select_threshold_for_sensitivity(labels, probabilities, 0.75)

        self.assertAlmostEqual(selected["threshold"], 0.6)
        self.assertEqual(selected["sensitivity"], 0.75)
        self.assertEqual(selected["specificity"], 1.0)
        self.assertTrue(sweep.loc[sweep.threshold == 0.6, "meets_minimum_sensitivity"].iloc[0])

    def test_inference_threshold_overrides_historical_evaluation_threshold(self):
        metadata = {
            "evaluation": {"threshold": 0.5},
            "inference": {"decision_threshold": 0.19498},
        }

        self.assertEqual(configured_binary_threshold(metadata), 0.19498)
        self.assertEqual(configured_binary_threshold({"evaluation": {"threshold": 0.5}}), 0.5)

    def test_run_model_uses_the_configured_number_of_grades(self):
        grade_model, is_five_class = create_run_model({
            "classes": [0, 1, 2, 3, 4],
            "training": {"classifier_dropout": 0.3},
        })
        binary_model, is_binary = create_run_model({
            "training": {
                "model_name": "convnext_tiny",
                "classifier_dropout": 0.3,
            },
        })

        self.assertTrue(is_five_class)
        self.assertIsInstance(grade_model.classifier[2], nn.Sequential)
        self.assertEqual(grade_model.classifier[2][1].out_features, 5)
        self.assertFalse(is_binary)
        self.assertEqual(binary_model.classifier[2][1].out_features, 1)


if __name__ == "__main__":
    unittest.main()
