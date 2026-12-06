import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from modules.ai_models.metrics import calculate_metrics
from modules.benchmark.benchmark_runner import benchmark_classical
from modules.benchmark.storage import save_csv, save_json


class Phase5Tests(unittest.TestCase):
    def test_metrics_calculation(self):
        result = calculate_metrics(["tabby", "tabby", "dog", "dog"],
                                   ["tabby", "dog", "dog", "dog"],
                                   ["tabby", "dog"])
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertEqual(result["confusion_matrix"].shape, (2, 2))
        self.assertIn("Precision", result["per_class"]["tabby"])

    def test_synthetic_canny_benchmark(self):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        import cv2
        cv2.rectangle(image, (20, 20), (100, 90), (255, 255, 255), -1)
        result = benchmark_classical("Canny", image, {"Minimum": 50, "Maximum": 150})
        self.assertEqual(result["Availability"], "Ready")
        self.assertGreaterEqual(result["Time ms"], 0)
        self.assertIn("Edge pixels", result)

    def test_synthetic_orb_benchmark(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)
        result = benchmark_classical("ORB", image, {"Maximum features": 100})
        self.assertEqual(result["Availability"], "Ready")
        self.assertGreaterEqual(result["Keypoints"], 0)

    def test_invalid_zip_rejection(self):
        from modules.ai_models.evaluation import extract_dataset_zip
        with tempfile.TemporaryDirectory() as directory:
            bad_zip = Path(directory) / "bad.zip"
            bad_zip.write_bytes(b"not a zip")
            with bad_zip.open("rb") as uploaded:
                with self.assertRaises(zipfile.BadZipFile):
                    extract_dataset_zip(uploaded, Path(directory) / "output")

    def test_empty_dataset_rejection(self):
        from modules.ai_models.evaluation import discover_class_images
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                discover_class_images(directory)

    def test_json_numpy_serialization(self):
        payload = {"matrix": np.array([[1, 0], [0, 1]], dtype=np.int64), "score": np.float32(0.75)}
        json_path = save_json("test_phase5_numpy.json", payload)
        self.assertTrue(json_path.exists())
        json_path.unlink()

    def test_csv_json_export(self):
        rows = [{"Algorithm": "Canny", "Average ms": 1.25, "Availability": "Ready"}]
        csv_path = save_csv("test_phase5.csv", rows)
        json_path = save_json("test_phase5.json", {"rows": rows})
        self.assertTrue(csv_path.exists())
        self.assertTrue(json_path.exists())
        csv_path.unlink()
        json_path.unlink()


if __name__ == "__main__":
    unittest.main()
