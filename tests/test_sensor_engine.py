"""Offline unit tests for core.sensor_engine."""
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import core.sensor_engine as se


def _make_response(status_code=200, payload=None, json_error=None):
    resp = Mock()
    resp.status_code = status_code
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = payload
    return resp


def _valid_weather_payload(temp=25.0, humidity=50.0, wind_speed=5.0, rain=None):
    payload = {
        "main": {"temp": temp, "humidity": humidity},
        "wind": {"speed": wind_speed},
    }
    if rain is not None or "rain" in ("rain",):
        payload["rain"] = rain
    return payload


class SensorEngineTests(unittest.TestCase):
    def setUp(self):
        with se._CACHE_LOCK:
            se._WEATHER_CACHE.clear()
            se._SATELLITE_CACHE.clear()
            forecast_cache = getattr(se, "_FORECAST_CACHE", None)
            if forecast_cache is not None:
                forecast_cache.clear()

    def test_https_agro_url_and_lazy_ground_truth(self):
        def fake_get(url, timeout=5):
            if "agromonitoring.com" in url:
                self.assertTrue(url.startswith("https://api.agromonitoring.com/"))
                return _make_response(200, {"moisture": 0.42, "t0": 300.15})
            return _make_response(200, _valid_weather_payload())

        with patch.object(se.requests, "get", side_effect=fake_get) as mock_get:
            engine = se.CropEchoEngine(
                16.3, 80.4, crop_type="Wheat", agro_api_key="agro-secret", weather_api_key="wx-secret"
            )
            # Zero AgroMonitoring call during __init__
            called_urls = [call.args[0] for call in mock_get.call_args_list]
            self.assertEqual(len(called_urls), 1)
            self.assertIn("openweathermap.org", called_urls[0])

            # Accessing ground_truth triggers AgroMonitoring lazily exactly once
            truth = engine.ground_truth
            self.assertAlmostEqual(truth["moisture"], 42.0, places=4)
            self.assertAlmostEqual(truth["surface_temp"], 27.0, places=4)
            self.assertEqual(mock_get.call_count, 2)
            _ = engine.ground_truth
            self.assertEqual(mock_get.call_count, 2)

    def test_log_redaction_never_prints_secret_or_url(self):
        wx_secret = "SUPER_SECRET_WX_KEY_123"
        agro_secret = "SUPER_SECRET_AGRO_KEY_456"
        stdout = io.StringIO()
        with (
            patch.object(
                se.requests,
                "get",
                side_effect=RuntimeError(
                    f"HTTPSConnectionPool failed for https://example.com?appid={wx_secret}&k={agro_secret}"
                ),
            ),
            contextlib.redirect_stdout(stdout),
        ):
            engine = se.CropEchoEngine(
                10.0, 20.0, crop_type="Wheat", agro_api_key=agro_secret, weather_api_key=wx_secret
            )
            self.assertIsNone(engine.ground_truth)

        output = stdout.getvalue()
        self.assertIn("RuntimeError", output)
        self.assertNotIn(wx_secret, output)
        self.assertNotIn(agro_secret, output)
        self.assertNotIn("appid=", output)

    def test_json_nulls_handled_safely(self):
        # OpenWeather rain: None and rain: {"1h": None} -> rain == 0.0
        for rain_val in (None, {"1h": None}):
            with self.subTest(rain=rain_val):
                payload = _valid_weather_payload(rain=rain_val)
                parsed = se._parse_weather_payload(payload)
                self.assertEqual(parsed["rain"], 0.0)

        # AgroMonitoring null moisture/t0 -> rejected, _get_satellite_ground_truth returns None
        for bad_payload in ({"moisture": None, "t0": 300.0}, {"moisture": 0.4, "t0": None}, {"moisture": True, "t0": 300.0}):
            with self.subTest(agro=bad_payload):
                with se._CACHE_LOCK:
                    se._SATELLITE_CACHE.clear()
                with (
                    patch.object(se.requests, "get", return_value=_make_response(200, bad_payload)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    engine = se.CropEchoEngine(1.0, 2.0, agro_api_key="agro-key")
                    self.assertIsNone(engine.ground_truth)

    def test_satellite_error_returns_none_and_negative_caches_60s(self):
        fake_time = [1000.0]

        def monotonic():
            return fake_time[0]

        with (
            patch.object(se.time, "monotonic", side_effect=monotonic),
            patch.object(se.requests, "get", return_value=_make_response(500, {})) as mock_get,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            e1 = se.CropEchoEngine(12.345, 56.789, agro_api_key="agro-key")
            self.assertIsNone(e1.ground_truth)
            self.assertEqual(mock_get.call_count, 1)

            # Within 60s TTL -> negative cache sentinel returned without crashing or refetching
            fake_time[0] += 59.0
            e2 = se.CropEchoEngine(12.345, 56.789, agro_api_key="agro-key")
            self.assertIsNone(e2.ground_truth)
            self.assertEqual(mock_get.call_count, 1)

            # After 60s TTL -> retries upstream
            fake_time[0] += 2.0
            mock_get.return_value = _make_response(200, {"moisture": 0.35, "t0": 298.15})
            e3 = se.CropEchoEngine(12.345, 56.789, agro_api_key="agro-key")
            self.assertAlmostEqual(e3.ground_truth["moisture"], 35.0, places=4)
            self.assertEqual(mock_get.call_count, 2)

    def test_bounded_ordered_dict_cache_eviction(self):
        for i in range(se._MAX_CACHE_ENTRIES + 20):
            se._set_cached(se._WEATHER_CACHE, (i, 0), {"temp": float(i)})
        self.assertEqual(len(se._WEATHER_CACHE), se._MAX_CACHE_ENTRIES)
        # Oldest entries evicted, newest retained
        self.assertNotIn((0, 0), se._WEATHER_CACHE)
        self.assertIn((se._MAX_CACHE_ENTRIES + 19, 0), se._WEATHER_CACHE)

    def test_wheat_only_gating_and_water_used_m3(self):
        wheat = se.CropEchoEngine(16.3, 80.4, crop_type="Wheat")
        wheat.weather_data = {"temp": 38.0, "humidity": 40.0, "rain": 0.0, "wind_speed": 10.0, "uvi": 5}
        self.assertTrue(wheat.fetch_weather_alerts()["active"])
        stage, stage_num = wheat.get_growth_stage("2026-01-15")
        self.assertIsInstance(stage, str)
        self.assertGreaterEqual(stage_num, 1)
        y = wheat.predict_yield(50.0, 0.7)
        metrics = wheat.get_sustainability_metrics(y)
        self.assertIn("water_used_m3", metrics)
        self.assertNotIn("water_used", metrics)
        self.assertIsInstance(metrics["water_used_m3"], int)

        for crop in ("Paddy", "Cotton"):
            with self.subTest(crop=crop):
                engine = se.CropEchoEngine(16.3, 80.4, crop_type=crop)
                engine.weather_data = {"temp": 38.0, "humidity": 40.0, "rain": 20.0, "wind_speed": 60.0, "uvi": 5}
                alert = engine.fetch_weather_alerts()
                self.assertTrue(alert["active"])
                self.assertEqual(alert["title"], "High Wind Alert")
                self.assertEqual(engine.get_growth_stage("2026-01-15"), ("N/A (Wheat only)", 0))
                self.assertEqual(engine.predict_yield(50.0, 0.7), "N/A")
                self.assertEqual(
                    engine.get_sustainability_metrics("N/A"),
                    {"wue_score": "N/A", "status": "Pending", "water_used_m3": "N/A"},
                )

        unknown = se.CropEchoEngine(16.3, 80.4, crop_type="Barley")
        unknown.weather_data = {"temp": 45.0, "humidity": 20.0, "rain": 50.0, "wind_speed": 80.0, "uvi": 9}
        self.assertEqual(unknown.fetch_weather_alerts(), {"active": False})

    def test_invalid_sowing_date_does_not_raise(self):
        wheat = se.CropEchoEngine(16.3, 80.4, crop_type="Wheat")
        stage, stage_num = wheat.get_growth_stage("not-a-date")
        self.assertEqual((stage, stage_num), ("Germination", 1))

    def test_forecast_alerts_url_crops_and_deduplication(self):
        forecast_payload = {
            "list": [
                {
                    "dt_txt": "2026-12-28 06:00:00",
                    "main": {"temp": 44.0, "humidity": 40},
                    "wind": {"speed": 18.0},
                    "rain": {"3h": 45.0},
                },
                {
                    "dt_txt": "2026-12-28 12:00:00",
                    "main": {"temp": 45.0, "humidity": 35},
                    "wind": {"speed": 19.0},
                    "rain": {"3h": 50.0},
                },
                {
                    "dt_txt": "2026-12-29 06:00:00",
                    "main": {"temp": 1.0, "humidity": 80},
                    "wind": {"speed": 2.0},
                    "rain": {"3h": None},
                },
            ]
        }

        for idx, crop in enumerate(("Wheat", "Paddy", "Cotton")):
            with self.subTest(crop=crop):
                forecast_urls = []

                def fake_get(url, timeout=5):
                    if "/data/2.5/forecast" in url:
                        forecast_urls.append(url)
                        return _make_response(200, forecast_payload)
                    return _make_response(200, _valid_weather_payload())

                with patch.object(se.requests, "get", side_effect=fake_get):
                    engine = se.CropEchoEngine(
                        16.3 + idx, 80.4 + idx, crop_type=crop, weather_api_key="wx-forecast-key"
                    )
                    result = engine.fetch_forecast_alerts()

                self.assertEqual(len(forecast_urls), 1)
                self.assertTrue(
                    forecast_urls[0].startswith("https://api.openweathermap.org/data/2.5/forecast"),
                    forecast_urls[0],
                )
                self.assertTrue(result["available"])
                alerts = result["alerts"]
                self.assertGreater(len(alerts), 0)

                seen_keys = set()
                for alert in alerts:
                    self.assertIn(alert["type"], ("warning", "danger"))
                    self.assertTrue(alert["date"])
                    self.assertTrue(alert["title"])
                    self.assertTrue(alert["message"])
                    key = (alert["date"], alert["title"])
                    self.assertNotIn(key, seen_keys, f"Duplicate forecast alert for {key}")
                    seen_keys.add(key)

                # All severe alerts on 2026-12-28 should exist with deduplicated (date, title).
                self.assertTrue(any(a["date"] == "2026-12-28" for a in alerts))

                # Wheat frost on 2026-12-29 should trigger an alert.
                if crop == "Wheat":
                    self.assertTrue(any(a["date"] == "2026-12-29" for a in alerts))

    def test_forecast_alerts_rain_null_and_cache_hit(self):
        mild_payload = {
            "list": [
                {
                    "dt_txt": "2026-12-28 06:00:00",
                    "main": {"temp": 24.0, "humidity": 55},
                    "wind": {"speed": 2.0},
                    "rain": None,
                },
                {
                    "dt_txt": "2026-12-28 12:00:00",
                    "main": {"temp": 25.0, "humidity": 50},
                    "wind": {"speed": 3.0},
                    "rain": {"3h": None},
                },
            ]
        }
        forecast_calls = [0]

        def fake_get(url, timeout=5):
            if "/data/2.5/forecast" in url:
                forecast_calls[0] += 1
                return _make_response(200, mild_payload)
            return _make_response(200, _valid_weather_payload())

        with patch.object(se.requests, "get", side_effect=fake_get):
            e1 = se.CropEchoEngine(19.1, 72.8, crop_type="Wheat", weather_api_key="wx-key")
            r1 = e1.fetch_forecast_alerts()
            r2 = e1.fetch_forecast_alerts()
            e2 = se.CropEchoEngine(19.1, 72.8, crop_type="Wheat", weather_api_key="wx-key")
            r3 = e2.fetch_forecast_alerts()

        self.assertEqual(r1, {"available": True, "alerts": []})
        self.assertEqual(r2, {"available": True, "alerts": []})
        self.assertEqual(r3, {"available": True, "alerts": []})
        self.assertEqual(forecast_calls[0], 1)

    def test_forecast_alerts_errors_negative_cache_and_log_redaction(self):
        secret = "SUPER_SECRET_FORECAST_KEY_789"
        fake_time = [2000.0]

        def monotonic():
            return fake_time[0]

        # 1) Non-200 HTTP response returns unavailable and negative-caches for 60s.
        forecast_calls = [0]

        def http_err_get(url, timeout=5):
            if "/data/2.5/forecast" in url:
                forecast_calls[0] += 1
                return _make_response(503, {})
            return _make_response(200, _valid_weather_payload())

        stdout = io.StringIO()
        with (
            patch.object(se.time, "monotonic", side_effect=monotonic),
            patch.object(se.requests, "get", side_effect=http_err_get),
            contextlib.redirect_stdout(stdout),
        ):
            engine = se.CropEchoEngine(22.5, 88.3, crop_type="Wheat", weather_api_key=secret)
            self.assertEqual(engine.fetch_forecast_alerts(), {"available": False, "alerts": []})
            self.assertEqual(forecast_calls[0], 1)

            fake_time[0] += 59.0
            self.assertEqual(engine.fetch_forecast_alerts(), {"available": False, "alerts": []})
            self.assertEqual(forecast_calls[0], 1)

            fake_time[0] += 2.0
            self.assertEqual(engine.fetch_forecast_alerts(), {"available": False, "alerts": []})
            self.assertEqual(forecast_calls[0], 2)

        output = stdout.getvalue()
        self.assertNotIn(secret, output)
        self.assertNotIn("appid=", output)

        # 2) Invalid JSON returns unavailable and never leaks key.
        def bad_json_get(url, timeout=5):
            if "/data/2.5/forecast" in url:
                return _make_response(200, json_error=ValueError("invalid json"))
            return _make_response(200, _valid_weather_payload())

        stdout_json = io.StringIO()
        with (
            patch.object(se.requests, "get", side_effect=bad_json_get),
            contextlib.redirect_stdout(stdout_json),
        ):
            engine = se.CropEchoEngine(23.5, 89.3, crop_type="Paddy", weather_api_key=secret)
            self.assertEqual(engine.fetch_forecast_alerts(), {"available": False, "alerts": []})
        self.assertNotIn(secret, stdout_json.getvalue())
        self.assertNotIn("appid=", stdout_json.getvalue())

        # 3) Exception containing appid=<secret> never leaks key or URL.
        def raising_get(url, timeout=5):
            if "/data/2.5/forecast" in url:
                raise RuntimeError(f"Connection failed for https://api.openweathermap.org/data/2.5/forecast?appid={secret}")
            return _make_response(200, _valid_weather_payload())

        stdout_exc = io.StringIO()
        with (
            patch.object(se.requests, "get", side_effect=raising_get),
            contextlib.redirect_stdout(stdout_exc),
        ):
            engine = se.CropEchoEngine(24.5, 90.3, crop_type="Cotton", weather_api_key=secret)
            self.assertEqual(engine.fetch_forecast_alerts(), {"available": False, "alerts": []})
        exc_out = stdout_exc.getvalue()
        self.assertIn("RuntimeError", exc_out)
        self.assertNotIn(secret, exc_out)
        self.assertNotIn("appid=", exc_out)

    def test_forecast_alerts_without_api_key(self):
        with patch.object(se.requests, "get") as mock_get:
            engine = se.CropEchoEngine(16.3, 80.4, crop_type="Wheat", weather_api_key=None)
            self.assertEqual(engine.fetch_forecast_alerts(), {"available": False, "alerts": []})
            mock_get.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
