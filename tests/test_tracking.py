import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tracking import FaceTracker, intersection_over_union


class TrackingTests(unittest.TestCase):
    def test_small_movement_keeps_identity(self):
        tracker = FaceTracker()
        first = tracker.update([(10, 10, 80, 80)])
        second = tracker.update([(25, 14, 80, 80)])
        self.assertEqual(first[0][0], second[0][0])

    def test_tracks_are_distinct_when_detection_order_changes(self):
        tracker = FaceTracker()
        first = tracker.update([(0, 0, 80, 80), (100, 0, 80, 80)])
        second = tracker.update([(102, 0, 80, 80), (2, 0, 80, 80)])
        self.assertEqual([t[0] for t in second], [first[1][0], first[0][0]])

    def test_disappeared_or_new_face_gets_fresh_id(self):
        tracker = FaceTracker()
        first = tracker.update([(0, 0, 80, 80)])
        self.assertEqual(tracker.update([]), [])
        self.assertNotEqual(first[0][0], tracker.update([(0, 0, 80, 80)])[0][0])

    def test_iou(self):
        self.assertEqual(intersection_over_union((0,0,10,10), (0,0,10,10)), 1)
        self.assertEqual(intersection_over_union((0,0,10,10), (11,0,10,10)), 0)
        self.assertAlmostEqual(intersection_over_union((0,0,10,10), (5,0,10,10)), 1/3)


if __name__ == "__main__":
    unittest.main()
