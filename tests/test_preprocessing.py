import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from utils import preprocess_face
from face_detector import HaarFaceDetector
from unittest.mock import Mock
import cv2


class PreprocessingTests(unittest.TestCase):
    def test_resize_produces_expected_model_shape(self):
        face = np.arange(80 * 60, dtype=np.uint8).reshape(80, 60)
        result = preprocess_face(face)
        self.assertEqual(result.shape, (1, 48, 48, 1))
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_normalized_input_remains_normalized(self):
        face = np.full((48, 48), 0.5, dtype=np.float32)
        result = preprocess_face(face)
        self.assertAlmostEqual(float(result.mean()), 0.5, places=4)

    def test_dark_integer_crop_is_not_confused_with_normalized_input(self):
        face = np.ones((48, 48), dtype=np.uint8)
        np.testing.assert_allclose(preprocess_face(face), 1 / 255)

    def test_invalid_pixels_are_rejected(self):
        for face in (np.full((48,48), np.nan), np.full((48,48), 1.5), np.full((48,48), -1)):
            with self.subTest(face=face[0,0]), self.assertRaises(ValueError):
                preprocess_face(face)

    def test_equalization_is_only_used_for_detection(self):
        detector = HaarFaceDetector.__new__(HaarFaceDetector)
        detector.detector = Mock()
        detector.detector.detectMultiScale.return_value = [(0,0,2,2)]
        detector.min_size = (2,2)
        detector.scale_factor = 1.1
        detector.min_neighbors = 5
        gray = np.array([[10,20],[30,40]], dtype=np.uint8)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        _, crop_source = detector.detect(frame)
        np.testing.assert_array_equal(crop_source, gray)
        observed = detector.detector.detectMultiScale.call_args.args[0]
        np.testing.assert_array_equal(observed, cv2.equalizeHist(gray))

    def test_non_grayscale_input_is_rejected(self):
        face = np.zeros((48, 48, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            preprocess_face(face)

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_face(np.empty((0, 0), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
