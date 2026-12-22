import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import load_fer2013


class DatasetTests(unittest.TestCase):
    def make_csv(self, invalid_label="1", invalid_pixel="255"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "fer.csv"
        normal = " ".join(["255"] * 2304)
        pixels = " ".join([invalid_pixel] * 2304)
        path.write_text("emotion,pixels,Usage\n"
                        f"{invalid_label},{pixels},Training\n"
                        f"2,{normal},PublicTest\n"
                        f"3,{normal},PrivateTest\n")
        return path

    def test_valid_data(self):
        splits = load_fer2013(self.make_csv())
        self.assertEqual([int(y[0]) for _, y in splits], [1, 2, 3])
        self.assertEqual(splits[0][0].shape, (1,48,48,1))
        self.assertEqual(float(splits[0][0].min()), 1.0)

    def test_rejects_fractional_label(self):
        with self.assertRaises(ValueError):
            load_fer2013(self.make_csv(invalid_label="1.5"))

    def test_rejects_out_of_range_pixel(self):
        with self.assertRaises(ValueError):
            load_fer2013(self.make_csv(invalid_pixel="256"))


if __name__ == "__main__":
    unittest.main()
