import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from modules.ai_models.evaluation import (
    discover_class_images,
    evaluate_classification_records,
)


class DatasetEvaluationTests(unittest.TestCase):
    categories = ["tabby, tabby cat", "golden retriever"]

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.tabby_path = self._write_image("tabby/valid.png")
        self.dog_path = self._write_image("golden retriever/dog.png")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_image(self, relative_path):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(path)
        return path

    def _write_corrupt_image(self, relative_path):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not an image")
        return path

    def test_all_classes_compatible_are_evaluated(self):
        class_names, records = discover_class_images(self.root)
        result = evaluate_classification_records(
            records, class_names, self.categories, lambda _image: "tabby"
        )

        self.assertEqual(result["unsupported_classes"], [])
        self.assertEqual(result["total_discovered"], 2)
        self.assertEqual(result["successfully_evaluated"], 2)
        self.assertEqual(result["failed_images"], 0)
        self.assertEqual(result["skipped_images"], 0)
        self.assertIsNotNone(result["metrics"])

    def test_one_incompatible_class_blocks_entire_evaluation(self):
        predictor = Mock(return_value="tabby")
        result = evaluate_classification_records(
            [(str(self.tabby_path), "tabby"), (str(self.dog_path), "cats")],
            ["tabby", "cats"],
            self.categories,
            predictor,
        )

        self.assertEqual(result["unsupported_classes"], ["cats"])
        self.assertEqual(result["successfully_evaluated"], 0)
        self.assertEqual(result["skipped_images"], 2)
        self.assertIsNone(result["metrics"])
        predictor.assert_not_called()

    def test_multiple_incompatible_classes_are_reported(self):
        result = evaluate_classification_records(
            [(str(self.tabby_path), "cats"), (str(self.dog_path), "flowers")],
            ["cats", "flowers"],
            self.categories,
            Mock(return_value="tabby"),
        )

        self.assertEqual(result["unsupported_classes"], ["cats", "flowers"])
        self.assertIsNone(result["metrics"])
        self.assertEqual(result["skipped_images"], 2)

    def test_empty_class_folders_return_zero_discovered_images(self):
        empty_root = self.root / "empty"
        (empty_root / "tabby").mkdir(parents=True)
        (empty_root / "golden retriever").mkdir()

        class_names, records = discover_class_images(empty_root)
        result = evaluate_classification_records(
            records, class_names, self.categories, Mock(return_value="tabby")
        )

        self.assertEqual(result["total_discovered"], 0)
        self.assertEqual(result["successfully_evaluated"], 0)
        self.assertEqual(result["skipped_images"], 0)
        self.assertIsNone(result["metrics"])

    def test_corrupted_image_is_reported_as_failed_and_skipped(self):
        corrupt_path = self._write_corrupt_image("tabby/corrupt.png")
        result = evaluate_classification_records(
            [(str(corrupt_path), "tabby")],
            ["tabby"],
            self.categories,
            Mock(return_value="tabby"),
        )

        self.assertEqual(result["total_discovered"], 1)
        self.assertEqual(result["successfully_evaluated"], 0)
        self.assertEqual(result["failed_images"], 1)
        self.assertEqual(result["skipped_images"], 1)
        self.assertIn("UnidentifiedImageError", result["skipped_details"][0]["Reason"])
        self.assertIsNone(result["metrics"])

    def test_zero_successful_samples_do_not_produce_metrics(self):
        result = evaluate_classification_records(
            [(str(self.tabby_path), "tabby")],
            ["tabby"],
            self.categories,
            Mock(side_effect=RuntimeError("inference failed")),
        )

        self.assertEqual(result["total_discovered"], 1)
        self.assertEqual(result["successfully_evaluated"], 0)
        self.assertEqual(result["failed_images"], 1)
        self.assertEqual(result["skipped_images"], 1)
        self.assertIsNone(result["metrics"])

    def test_evaluated_and_skipped_counts_match_metrics_samples(self):
        corrupt_path = self._write_corrupt_image("golden retriever/corrupt.png")
        records = [
            (str(self.tabby_path), "tabby"),
            (str(self.dog_path), "golden retriever"),
            (str(corrupt_path), "golden retriever"),
        ]
        result = evaluate_classification_records(
            records, ["tabby", "golden retriever"], self.categories,
            lambda _image: "tabby",
        )

        self.assertEqual(result["total_discovered"], 3)
        self.assertEqual(result["successfully_evaluated"], 2)
        self.assertEqual(result["failed_images"], 1)
        self.assertEqual(result["skipped_images"], 1)
        self.assertEqual(sum(result["skipped_reasons"].values()), 1)
        self.assertAlmostEqual(result["metrics"]["accuracy"], 0.5)

    def test_sample_limit_tracks_unselected_images_as_skipped(self):
        self._write_image("tabby/second.png")
        class_names, records, total_discovered = discover_class_images(
            self.root, limit_per_class=1, include_total=True
        )
        result = evaluate_classification_records(
            records, class_names, self.categories, lambda _image: "tabby",
            total_discovered=total_discovered,
        )

        self.assertEqual(total_discovered, 3)
        self.assertEqual(result["selected_for_evaluation"], 2)
        self.assertEqual(result["successfully_evaluated"], 2)
        self.assertEqual(result["skipped_images"], 1)
        self.assertEqual(
            result["skipped_reasons"]["Not selected because of the per-class sample limit."],
            1,
        )

    def test_partial_class_mapping_never_produces_metrics(self):
        result = evaluate_classification_records(
            [(str(self.tabby_path), "tabby"), (str(self.dog_path), "custom dogs")],
            ["tabby", "custom dogs"],
            self.categories,
            Mock(return_value="tabby"),
        )

        self.assertEqual(result["unsupported_classes"], ["custom dogs"])
        self.assertIsNone(result["metrics"])

    def test_prediction_outside_dataset_counts_as_incorrect_not_skipped(self):
        result = evaluate_classification_records(
            [(str(self.tabby_path), "tabby")],
            ["tabby"],
            self.categories,
            lambda _image: "golden retriever",
        )

        self.assertEqual(result["successfully_evaluated"], 1)
        self.assertEqual(result["skipped_images"], 0)
        self.assertEqual(result["metrics"]["accuracy"], 0.0)
        self.assertIn(
            "Outside dataset classes",
            result["metrics"]["confusion_matrix_labels"],
        )


if __name__ == "__main__":
    unittest.main()
