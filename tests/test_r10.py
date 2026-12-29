import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import r10_report


class R10Report(unittest.TestCase):
    def test_derived_figures(self):
        self.assertEqual(r10_report.check(), [])


if __name__ == "__main__":
    unittest.main()
