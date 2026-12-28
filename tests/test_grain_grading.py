"""Offline unit tests for core/grain_grading.py."""
import unittest
from core.grain_grading import grade_grain_detections


class GrainGradingTests(unittest.TestCase):
    def test_ungraded_when_empty(self):
        res = grade_grain_detections([])
        self.assertEqual(res["grade"], "Ungraded")
        self.assertEqual(res["total_count"], 0)
        self.assertEqual(res["healthy_pct"], 0.0)

    def test_grade_a_b_c_boundaries(self):
        # 18 healthy, 2 bad, 0 impurity -> 90% healthy, 0% impurity -> Grade A
        a = grade_grain_detections([{"name": "healthy seed"}] * 18 + [{"name": "bad seed"}] * 2)
        self.assertEqual(a["grade"], "Grade A")
        self.assertEqual(a["healthy_pct"], 90.0)

        # 19 healthy, 0 bad, 1 impurity -> 95% healthy, 5% impurity -> fails <=2% -> Grade B
        b = grade_grain_detections([{"name": "healthy seed"}] * 19 + [{"name": "impurity"}])
        self.assertEqual(b["grade"], "Grade B")
        self.assertEqual(b["impurity_pct"], 5.0)

        # 14 healthy, 5 bad, 1 impurity -> 70% healthy -> Grade C
        c = grade_grain_detections([{"name": "healthy seed"}] * 14 + [{"name": "bad seed"}] * 5 + [{"name": "impurity"}])
        self.assertEqual(c["grade"], "Grade C")

    def test_ignores_unknown_and_non_dict_items(self):
        res = grade_grain_detections([
            {"name": "healthy seed"},
            {"name": "unknown label"},
            "bad-item",
            None,
        ])
        self.assertEqual(res["total_count"], 1)
        self.assertEqual(res["grade"], "Grade A")


if __name__ == "__main__":
    unittest.main(verbosity=2)
