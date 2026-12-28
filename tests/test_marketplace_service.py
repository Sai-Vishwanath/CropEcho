"""Unit tests for core.marketplace_service validation helpers."""
import unittest

from core import marketplace_service


class MarketplaceServiceTests(unittest.TestCase):
    def _valid_listing(self, **overrides):
        data = {
            "listing_type": "sell_harvest",
            "category": "Wheat",
            "title": "Grade A Sharbati Wheat",
            "description": "Sun-dried fresh rabi harvest, 12% moisture.",
            "price_inr": "2450.5",
            "unit": "quintal",
            "quantity": "20",
            "location": "Ludhiana, Punjab",
        }
        data.update(overrides)
        return data

    def test_valid_listing_passes_and_normalizes(self):
        cleaned, err = marketplace_service.validate_listing_form(
            self._valid_listing(unit="QUINTAL", description="   ", price_inr="2450.556")
        )
        self.assertIsNone(err)
        self.assertEqual(cleaned["unit"], "quintal")
        self.assertIsNone(cleaned["description"])
        self.assertEqual(cleaned["price_inr"], 2450.56)
        self.assertEqual(cleaned["quantity"], 20.0)

    def test_invalid_listing_type_category_unit(self):
        for field, bad_val in [
            ("listing_type", "auction"),
            ("category", "Weapons"),
            ("unit", "barrel"),
        ]:
            cleaned, err = marketplace_service.validate_listing_form(self._valid_listing(**{field: bad_val}))
            self.assertIsNone(cleaned)
            self.assertIsNotNone(err)

    def test_invalid_listing_bounds_and_non_finite(self):
        for overrides in [
            {"title": "ab"},
            {"title": "x" * 101},
            {"description": "d" * 1001},
            {"price_inr": "0"},
            {"price_inr": "nan"},
            {"price_inr": "inf"},
            {"price_inr": "10000001"},
            {"quantity": "0"},
            {"quantity": "-5"},
            {"quantity": "1000001"},
            {"location": "a"},
            {"location": "l" * 101},
        ]:
            cleaned, err = marketplace_service.validate_listing_form(self._valid_listing(**overrides))
            self.assertIsNone(cleaned, f"Expected failure for {overrides}")
            self.assertIsNotNone(err)

    def test_validate_inquiry_form(self):
        cleaned, err = marketplace_service.validate_inquiry_form({
            "message": " Interested in 10 quintals. ",
            "contact_info": " 9876543210 ",
        })
        self.assertIsNone(err)
        self.assertEqual(cleaned["message"], "Interested in 10 quintals.")
        self.assertEqual(cleaned["contact_info"], "9876543210")

        for bad in [
            {"message": "hi", "contact_info": "9876543210"},
            {"message": "m" * 501, "contact_info": "9876543210"},
            {"message": "Valid inquiry text", "contact_info": "123"},
            {"message": "Valid inquiry text", "contact_info": "c" * 121},
        ]:
            cleaned, err = marketplace_service.validate_inquiry_form(bad)
            self.assertIsNone(cleaned)
            self.assertIsNotNone(err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
