"""Offline unit tests for core/satellite_service.py."""
from datetime import datetime, timezone
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
import requests

from core import satellite_service as sat


def _square_feature(lon0, lat0, d_lon, d_lat):
    return {
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [lon0, lat0],
                [lon0 + d_lon, lat0],
                [lon0 + d_lon, lat0 + d_lat],
                [lon0, lat0 + d_lat],
                [lon0, lat0],
            ]],
        },
    }


class SatelliteServiceTests(unittest.TestCase):
    def test_area_and_geometry_hash(self):
        # ~0.002 deg x 0.002 deg near Ludhiana (30.9N) ~= 4.2 ha
        big = sat.extract_polygon_feature(_square_feature(75.85, 30.90, 0.002, 0.002))
        big_ha = sat.polygon_area_ha(big)
        self.assertGreater(big_ha, 3.0)
        self.assertLess(big_ha, 6.0)

        # ~0.0005 deg x 0.0005 deg ~= 0.27 ha (< 1 ha AgroMonitoring floor)
        small = sat.extract_polygon_feature(_square_feature(75.85, 30.90, 0.0005, 0.0005))
        self.assertLess(sat.polygon_area_ha(small), sat.MIN_AGRO_AREA_HA)

        # Canonical hash ignores extra properties and key order
        a = sat.extract_polygon_feature({"type": "Polygon", "coordinates": big["geometry"]["coordinates"]})
        self.assertEqual(sat.geometry_hash(big), sat.geometry_hash(a))

        with self.assertRaises(sat.SatelliteError):
            sat.extract_polygon_feature({"type": "MultiPolygon", "coordinates": []})

    def test_register_polygon_and_redacted_errors(self):
        feature = _square_feature(75.85, 30.90, 0.002, 0.002)
        with self.assertRaises(sat.SatelliteError) as ctx:
            sat.register_polygon("Plot", feature, "")
        self.assertEqual(ctx.exception.status_code, 503)

        secret = "SUPER_SECRET_AGRO_KEY_123"
        buf = io.StringIO()
        with patch.object(sat.requests, "post", side_effect=requests.ConnectionError(f"failed url?appid={secret}")):
            with redirect_stdout(buf):
                with self.assertRaises(sat.SatelliteError) as err:
                    sat.register_polygon("Plot", feature, secret)
        self.assertEqual(err.exception.status_code, 502)
        self.assertNotIn(secret, buf.getvalue())
        self.assertNotIn("appid", buf.getvalue())

        ok_resp = Mock(status_code=201)
        ok_resp.json.return_value = {"id": "poly_abc", "area": 4.21}
        with patch.object(sat.requests, "post", return_value=ok_resp) as m_post:
            reg = sat.register_polygon("Plot", feature, secret)
        self.assertEqual(reg, {"id": "poly_abc", "area_ha": 4.21})
        self.assertTrue(m_post.call_args.args[0].startswith("https://"))
        self.assertFalse(m_post.call_args.kwargs["allow_redirects"])

    def test_fetch_ndvi_history_filters_invalid_and_sorts(self):
        resp = Mock(status_code=200)
        resp.json.return_value = [
            {"dt": 1766534400, "source": "s2", "cl": 12.5, "dc": 88, "data": {"mean": 0.72, "min": 0.4, "max": 0.85, "median": 0.71, "std": 0.08}},
            {"dt": 1766102400, "source": "s2", "cl": 5, "dc": 95, "data": {"mean": 0.61}},
            {"dt": 1766102400, "source": "s2", "data": {"mean": True}},          # bool rejected
            {"dt": 1766102400, "source": "s2", "data": {"mean": float("nan")}},  # NaN rejected
            "not-a-dict",
        ]
        with patch.object(sat.requests, "get", return_value=resp):
            rows = sat.fetch_ndvi_history("poly_abc", "k", now_utc=datetime(2026, 12, 27, tzinfo=timezone.utc))
        self.assertEqual(len(rows), 2)
        self.assertLessEqual(rows[0]["scene_date"], rows[1]["scene_date"])
        self.assertEqual(rows[-1]["ndvi_mean"], 0.72)
        self.assertEqual(rows[-1]["cloud_cover_pct"], 12.5)

    def test_scene_id_and_tile_proxy_guards(self):
        resp = Mock(status_code=200)
        resp.json.return_value = [
            {"dt": 100, "tile": {"ndvi": "https://api.agromonitoring.com/agro/1.0/tile/1.0/ndvi/{z}/{x}/{y}/old_scene?appid=x"}},
            {"dt": 200, "tile": {"ndvi": "https://api.agromonitoring.com/agro/1.0/tile/1.0/ndvi/{z}/{x}/{y}/scene_2026_12?appid=x"}},
        ]
        with patch.object(sat.requests, "get", return_value=resp):
            self.assertEqual(sat.fetch_latest_ndvi_scene_id("poly_abc", "k"), "scene_2026_12")

        with self.assertRaises(sat.SatelliteError) as ctx:
            sat.fetch_ndvi_tile_bytes("../bad", 14, 1, 1, "k")
        self.assertEqual(ctx.exception.status_code, 404)

        with self.assertRaises(sat.SatelliteError) as ctx:
            sat.fetch_ndvi_tile_bytes("scene_2026_12", 2, 10, 0, "k")
        self.assertEqual(ctx.exception.status_code, 400)

        non_img = Mock(status_code=200, headers={"Content-Type": "text/html"}, content=b"<html>")
        with patch.object(sat.requests, "get", return_value=non_img):
            with self.assertRaises(sat.SatelliteError) as ctx:
                sat.fetch_ndvi_tile_bytes("scene_2026_12", 14, 1, 1, "k")
            self.assertEqual(ctx.exception.status_code, 502)

        good_tile = Mock(status_code=200, headers={"Content-Type": "image/png"}, content=b"\x89PNGtile")
        with patch.object(sat.requests, "get", return_value=good_tile):
            body, ctype = sat.fetch_ndvi_tile_bytes("scene_2026_12", 14, 1, 1, "k")
        self.assertEqual((body, ctype), (b"\x89PNGtile", "image/png"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
