"""Unit tests for core.yield_model (Model 5 regional APY baseline)."""
from pathlib import Path
import unittest

from core import yield_model


class YieldModelTests(unittest.TestCase):
    def test_nearest_indian_state_bounds_and_match(self):
        self.assertEqual(yield_model.nearest_indian_state(30.9010, 75.8573), "Punjab")
        self.assertEqual(yield_model.nearest_indian_state(16.3067, 80.4365), "Andhra Pradesh")
        self.assertEqual(yield_model.nearest_indian_state(21.1458, 79.0882), "Maharashtra")
        # Outside India or invalid coords return None
        self.assertIsNone(yield_model.nearest_indian_state(51.5, -0.1))
        self.assertIsNone(yield_model.nearest_indian_state("bad", 75.0))
        self.assertIsNone(yield_model.nearest_indian_state(float("nan"), 75.0))

    def test_missing_bundle_returns_none(self):
        fake = Path(__file__).resolve().parent / "nonexistent_yield_bundle.joblib"
        self.assertIsNone(yield_model.load_yield_bundle(fake))

    def test_real_trained_bundle_predictions_if_present(self):
        v2_path = Path(__file__).resolve().parents[1] / "models" / "yield_model_bundle_v2.joblib"
        v1_path = Path(__file__).resolve().parents[1] / "models" / "yield_model_bundle.joblib"
        bundle_path = v2_path if v2_path.exists() else v1_path
        if not bundle_path.exists():
            self.skipTest("Trained yield bundle not present")
        bundle = yield_model.load_yield_bundle(bundle_path)
        for crop, lat, lon, low, high in [
            ("Wheat", 30.9010, 75.8573, 2.0, 6.5),
            ("Paddy", 16.3067, 80.4365, 1.5, 6.5),
            ("Cotton", 21.1458, 79.0882, 0.15, 1.0),
        ]:
            res = yield_model.predict_regional_yield(crop, lat, lon, bundle=bundle)
            self.assertIsNotNone(res)
            self.assertTrue(low <= res["yield_t_ha"] <= high, f"{crop}: {res}")
            self.assertIn("DES APY", res["source"])
            if bundle.get("schema_version") == 2:
                self.assertIn("NASA POWER", res["source"])
        # Unknown crop returns None
        self.assertIsNone(yield_model.predict_regional_yield("Barley", 30.9, 75.8, bundle=bundle))


if __name__ == "__main__":
    unittest.main(verbosity=2)
