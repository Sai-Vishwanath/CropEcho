"""Offline unit tests for sensor_sim."""
import contextlib
import importlib
import io
import unittest
from unittest.mock import Mock

import sensor_sim


def _resp(status_code=200, payload=None):
    resp = Mock()
    resp.status_code = status_code
    resp.json.return_value = payload
    if status_code >= 400:
        resp.raise_for_status.side_effect = sensor_sim.requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    return resp


class SensorSimTests(unittest.TestCase):
    def test_importable_without_system_exit(self):
        reloaded = importlib.reload(sensor_sim)
        self.assertTrue(callable(reloaded.main))
        self.assertTrue(callable(reloaded.validate_endpoint_url))

    def test_validate_endpoint_url(self):
        for valid in (
            "http://127.0.0.1:5000/api/sensor/upload",
            "http://localhost:5000/api/farms/active",
            "http://[::1]:5000/api/farms/active",
            "https://cropecho.example.com/api/sensor/upload",
            "https://127.0.0.1/api/sensor/upload",
        ):
            with self.subTest(valid=valid):
                self.assertEqual(sensor_sim.validate_endpoint_url(valid), valid)

        for invalid in (
            "",
            "   ",
            "ftp://example.com/api",
            "http://cropecho.example.com/api/sensor/upload",
            "https://user:pass@cropecho.example.com/api",
            "http://user@127.0.0.1:5000/api",
            "https://:secret@cropecho.example.com/api",
            "https://cropecho.example.com:99999/api",
            None,
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    sensor_sim.validate_endpoint_url(invalid)

    def test_validate_active_ids_rejects_bad_types(self):
        self.assertEqual(sensor_sim.validate_active_ids([1, 2, 2, 5]), [1, 2, 5])
        self.assertEqual(sensor_sim.validate_active_ids([]), [])
        for bad in (
            None,
            "1",
            {"id": 1},
            [True],
            [False],
            ["1"],
            [1.5],
            [{"id": 1}],
            [[1]],
            [0],
            [-3],
            [2**63],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sensor_sim.validate_active_ids(bad)

    def test_run_cycle_disables_redirects_and_prunes_deleted_farms(self):
        session = Mock()
        session.get.return_value = _resp(200, [1, 3])
        session.post.return_value = _resp(200, {"status": "ok"})
        farm_states = {
            1: {"moisture": 50.0, "ndvi": 0.6},
            2: {"moisture": 45.0, "ndvi": 0.55},  # deleted farm -> must be pruned
        }
        headers = {"X-Sensor-Token": "tok"}
        with contextlib.redirect_stdout(io.StringIO()):
            ok = sensor_sim.run_cycle(
                session,
                "http://127.0.0.1:5000/api/sensor/upload",
                "http://127.0.0.1:5000/api/farms/active",
                headers,
                farm_states,
            )
        self.assertTrue(ok)
        self.assertEqual(set(farm_states.keys()), {1, 3})
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])
        self.assertEqual(session.post.call_count, 2)
        for call in session.post.call_args_list:
            self.assertFalse(call.kwargs["allow_redirects"])

    def test_run_cycle_rejects_3xx_redirect_on_sync_and_post(self):
        session = Mock()
        session.get.return_value = _resp(302, [])
        farm_states = {1: {"moisture": 50.0, "ndvi": 0.6}}
        with contextlib.redirect_stdout(io.StringIO()):
            ok = sensor_sim.run_cycle(
                session,
                "http://127.0.0.1:5000/api/sensor/upload",
                "http://127.0.0.1:5000/api/farms/active",
                {"X-Sensor-Token": "tok"},
                farm_states,
            )
        self.assertFalse(ok)
        session.post.assert_not_called()

        # 3xx on POST is handled without following redirects
        session.get.return_value = _resp(200, [1])
        session.post.return_value = _resp(307, {})
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            ok = sensor_sim.run_cycle(
                session,
                "http://127.0.0.1:5000/api/sensor/upload",
                "http://127.0.0.1:5000/api/farms/active",
                {"X-Sensor-Token": "tok"},
                farm_states,
            )
        self.assertTrue(ok)
        self.assertIn("redirect", stdout.getvalue().lower())
        self.assertFalse(session.post.call_args.kwargs["allow_redirects"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
