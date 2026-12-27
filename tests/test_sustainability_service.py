"""Offline unit tests for core/sustainability_service.py."""
from datetime import date
import unittest

from core import sustainability_service as sus


class SustainabilityServiceTests(unittest.TestCase):
    def test_compute_water_m3(self):
        self.assertEqual(sus.compute_water_m3(60, 120), 7.2)
        self.assertEqual(sus.compute_water_m3(30, 50), 1.5)
        for rt, flow in ((0, 100), (60, -1), (True, 100), (float("nan"), 100)):
            with self.subTest(rt=rt, flow=flow):
                with self.assertRaises(ValueError):
                    sus.compute_water_m3(rt, flow)

    def test_recommend_irrigation_rain_aware(self):
        rain_fc = {"available": True, "alerts": [{"date": "2026-12-29", "title": "Heavy Rain Warning", "type": "danger"}]}
        clear_fc = {"available": True, "alerts": []}

        # Adequate moisture + rain ahead -> reduce/hold
        r_hold = sus.recommend_irrigation("Wheat", 45.0, rain_fc)
        self.assertEqual(r_hold["action"], "reduce")
        self.assertIn("2026-12-29", r_hold["reason"])

        # Dry soil + no rain -> increase
        r_inc = sus.recommend_irrigation("Wheat", 22.0, clear_fc)
        self.assertEqual(r_inc["action"], "increase")

        # Dry soil + rain ahead -> cautious light cycle
        r_light = sus.recommend_irrigation("Wheat", 22.0, rain_fc)
        self.assertEqual(r_light["action"], "maintain")

        # Over-wet soil -> reduce
        r_wet = sus.recommend_irrigation("Wheat", 72.0, clear_fc)
        self.assertEqual(r_wet["action"], "reduce")

        # In range -> maintain
        r_ok = sus.recommend_irrigation("Cotton", 40.0, clear_fc)
        self.assertEqual(r_ok["action"], "maintain")

        # Missing moisture or unknown crop -> unknown
        self.assertEqual(sus.recommend_irrigation("Wheat", None, clear_fc)["action"], "unknown")
        self.assertEqual(sus.recommend_irrigation("Barley", 40.0, clear_fc)["action"], "unknown")

    def test_compute_yearly_wue(self):
        irr = [
            {"date": date(2025, 1, 10), "water_m3": 2000.0, "energy_kwh": 50.0},
            {"date": date(2025, 2, 15), "water_m3": 2000.0, "energy_kwh": 55.0},
            {"date": date(2026, 1, 20), "water_m3": 3000.0, "energy_kwh": None},
        ]
        harv = [
            {"date": date(2025, 4, 1), "yield_tonnes": 4.4},
            {"date": date(2026, 4, 1), "yield_tonnes": 4.5},
        ]
        yearly = sus.compute_yearly_wue(irr, harv)
        self.assertEqual([r["year"] for r in yearly], [2025, 2026])
        self.assertEqual(yearly[0]["water_m3"], 4000.0)
        self.assertEqual(yearly[0]["energy_kwh"], 105.0)
        self.assertEqual(yearly[0]["wue_kg_per_m3"], 1.1)
        self.assertIsNone(yearly[1]["energy_kwh"])
        self.assertEqual(yearly[1]["wue_kg_per_m3"], 1.5)

    def test_compute_peer_benchmark_privacy_cohort(self):
        # Fewer than 3 farms -> locked!
        locked = sus.compute_peer_benchmark(1.1, [1.0, 1.1])
        self.assertFalse(locked["available"])
        self.assertEqual(locked["cohort_size"], 2)

        # >= 3 farms -> unlocked percentile & median
        unlocked = sus.compute_peer_benchmark(1.4, [0.9, 1.1, 1.4, 1.2])
        self.assertTrue(unlocked["available"])
        self.assertEqual(unlocked["cohort_size"], 4)
        self.assertEqual(unlocked["median_wue"], 1.15)
        self.assertEqual(unlocked["percentile"], 100)
        self.assertEqual(unlocked["status"], "above_median")

        # Missing target WUE -> locked
        self.assertFalse(sus.compute_peer_benchmark(None, [0.9, 1.1, 1.4])["available"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
