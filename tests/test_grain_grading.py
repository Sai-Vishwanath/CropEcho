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

    def test_sampled_only_when_coverage_below_half(self):
        dets = [{"name": "healthy seed"}] * 120 + [{"name": "unscored"}] * 608
        res = grade_grain_detections(dets, external_impurity_count=2)
        self.assertEqual(res["grade"], "Sampled Only")
        self.assertEqual(res["detected_total"], 728)
        self.assertEqual(res["unscored_count"], 608)
        self.assertEqual(res["impurity_count"], 2)
        self.assertEqual(res["impurity_source"], "YOLOv8n")
        self.assertAlmostEqual(res["coverage_pct"], 16.5, places=1)
        self.assertIn("608 Unscored", res["summary"])
        self.assertIn("2 Impurities (YOLOv8n)", res["summary"])

    def test_inconclusive_when_too_many_uncertain(self):
        dets = [{"name": "healthy seed"}] * 14 + [{"name": "uncertain"}] * 6
        res = grade_grain_detections(dets)
        self.assertEqual(res["grade"], "Inconclusive")
        self.assertEqual(res["uncertain_count"], 6)
        self.assertAlmostEqual(res["uncertain_pct"], 30.0, places=1)

    def test_external_impurities_prevent_false_grade_a(self):
        dets = [{"name": "healthy seed"}] * 20
        res = grade_grain_detections(dets, external_impurity_count=2)
        # 2 / (20 + 2) = 9.1% impurities -> must NOT be Grade A or Grade B
        self.assertEqual(res["grade"], "Grade C")
        self.assertEqual(res["impurity_count"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
