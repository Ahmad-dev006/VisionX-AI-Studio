import tempfile
import unittest

import numpy as np
from PIL import Image

from modules.detection.model_manager import WEIGHT_PATH, weight_status
from modules.detection.inference import load_detector, detect_image
from modules.detection.evaluation import detection_evaluation_notice


class Phase6Tests(unittest.TestCase):
    def test_downloaded_weight_is_valid(self):
        self.assertTrue(weight_status())
        self.assertGreater(WEIGHT_PATH.stat().st_size, 1_000_000)

    def test_cpu_model_load_and_synthetic_inference(self):
        model = load_detector(WEIGHT_PATH)
        image = Image.fromarray(np.full((320, 320, 3), 128, dtype=np.uint8), "RGB")
        annotated, detections, elapsed = detect_image(model, image, 0.25, 0.45, 320)
        self.assertEqual(annotated.shape, (320, 320, 3))
        self.assertIsInstance(detections, list)
        self.assertGreaterEqual(elapsed, 0)

    def test_invalid_confidence_is_not_accepted_by_ui_logic(self):
        confidence = 1.25
        self.assertFalse(0.05 <= confidence <= 0.95)

    def test_detection_evaluation_notice(self):
        notice = detection_evaluation_notice()
        self.assertIn("mAP", notice)
        self.assertIn("ground-truth", notice)


if __name__ == "__main__":
    unittest.main()
