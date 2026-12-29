"""Farm ownership regression tests. Run this file with the Flask test environment."""
import base64
import importlib.util
import io
import os
import re
from pathlib import Path
import shutil
import socket
import sqlite3
import sys
import tempfile
import unittest
from contextlib import chdir
from datetime import date, datetime, timedelta, timezone
from types import ModuleType
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

from sqlalchemy import event

_REAL_SQLITE_CONNECT = sqlite3.dbapi2.connect

VALID_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGPgSmYGAADrAHG/xnYCAAAAAElFTkSuQmCC"
)


class DashboardAccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(__file__).resolve().parents[2]
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.enterClassContext(chdir(root))
        shutil.copyfile(repo / "app.py", root / "app.py")
        shutil.copytree(repo / "templates", root / "templates")
        cls.enterClassContext(patch.dict(os.environ, {"SECRET_KEY": "session-fixture"}, clear=True))
        cls.enterClassContext(patch.object(socket.socket, "connect", side_effect=AssertionError("offline test")))

        database = root / "instance/cropecho.db"
        connect = sqlite3.dbapi2.connect

        def disposable_connect(path, *args, **kwargs):
            if Path(path).resolve() != database:
                raise AssertionError("SQLite destination outside the test instance")
            return connect(path, *args, **kwargs)

        cls.enterClassContext(patch.object(sqlite3.dbapi2, "connect", disposable_connect))
        cls.engine = Mock()
        cls.engine._CROP_BASELINES = {
            "Wheat": {"min": 35, "ideal": 60, "n": 15, "p": 12, "k": 20},
            "Paddy": {"min": 65, "ideal": 85, "n": 25, "p": 18, "k": 15},
            "Cotton": {"min": 25, "ideal": 50, "n": 12, "p": 10, "k": 25},
        }
        cls.engine.return_value.get_growth_stage.return_value = ("Test stage", 1)
        cls.engine.return_value.generate_sensor_data.return_value = {"soil_moisture": 50}
        cls.engine.return_value.get_satellite_mock.return_value = .65
        cls.engine.return_value.predict_yield.return_value = 4.0
        cls.engine.return_value.get_sustainability_metrics.return_value = {
            "wue_score": 1.0,
            "status": "Average",
            "water_used_m3": 4000,
        }
        cls.engine.return_value.fetch_weather_alerts.return_value = {"active": False}
        cls.engine.return_value.fetch_forecast_alerts.return_value = {"available": False, "alerts": []}
        cls.rag = Mock(return_value={
            "status": "success",
            "advice": "stub-rag-advice",
            "sources": ["cotton.pdf (p. 2)"],
            "validated": False,
        })
        cls.vision = Mock(return_value=("brown_rust", 98.0))
        cls.grain = Mock(return_value=[{"name": "healthy seed", "confidence": 0.95}])
        cls.model_available = Mock(side_effect=lambda c: c == "Wheat")
        modules = {}
        for name, symbol, stub in [
            ("dotenv", "load_dotenv", Mock()),
            ("core.sensor_engine", "CropEchoEngine", cls.engine),
            ("rag_engine", "get_rag_advice", cls.rag),
            ("inference.predict_grain", "predict_wheat_quality", cls.grain),
            ("inference.predict_disease", "predict_crop_disease", cls.vision),
        ]:
            modules[name] = ModuleType(name)
            setattr(modules[name], symbol, stub)
        modules["inference.predict_disease"].is_crop_disease_model_available = cls.model_available
        modules["inference.predict_disease"].predict_wheat_disease = cls.vision
        modules["inference.predict_grain"].predict_wheat_impurity = Mock(return_value=None)
        modules["inference.predict_grain"].predict_wheat_defect_cls = Mock(return_value=None)

        sat_spec = importlib.util.spec_from_file_location("core.satellite_service", repo / "core/satellite_service.py")
        sat_mod = importlib.util.module_from_spec(sat_spec)
        sat_spec.loader.exec_module(sat_mod)
        sus_spec = importlib.util.spec_from_file_location("core.sustainability_service", repo / "core/sustainability_service.py")
        sus_mod = importlib.util.module_from_spec(sus_spec)
        sus_spec.loader.exec_module(sus_mod)
        gg_spec = importlib.util.spec_from_file_location("core.grain_grading", repo / "core/grain_grading.py")
        gg_mod = importlib.util.module_from_spec(gg_spec)
        gg_spec.loader.exec_module(gg_mod)
        mp_spec = importlib.util.spec_from_file_location("core.marketplace_service", repo / "core/marketplace_service.py")
        mp_mod = importlib.util.module_from_spec(mp_spec)
        mp_spec.loader.exec_module(mp_mod)
        ym_mod = ModuleType("core.yield_model")
        ym_mod.predict_regional_yield = Mock(return_value=None)
        ym_mod.load_yield_bundle = Mock(return_value=None)
        core_pkg = ModuleType("core")
        core_pkg.__path__ = [str(repo / "core")]
        core_pkg.satellite_service = sat_mod
        core_pkg.sustainability_service = sus_mod
        core_pkg.grain_grading = gg_mod
        core_pkg.marketplace_service = mp_mod
        core_pkg.yield_model = ym_mod
        modules["core"] = core_pkg
        modules["core.satellite_service"] = sat_mod
        modules["core.sustainability_service"] = sus_mod
        modules["core.grain_grading"] = gg_mod
        modules["core.marketplace_service"] = mp_mod
        modules["core.yield_model"] = ym_mod

        spec = importlib.util.spec_from_file_location("dashboard_fixture", root / "app.py")
        a = importlib.util.module_from_spec(spec)
        cls.enterClassContext(patch.dict(sys.modules, {**modules, spec.name: a}))
        spec.loader.exec_module(a)
        a.init_db()
        cls.app_module = a
        cls.application = a.app
        cls.uploads = Path(a.app.config["UPLOAD_FOLDER"]).resolve()
        if cls.uploads != root / "instance/uploads":
            raise AssertionError("Unexpected upload destination")

        with a.app.app_context():
            engine = a.db.engine
            cls.addClassCleanup(engine.dispose)
            if engine.url.database != str(database) or not database.is_file():
                raise AssertionError("Unexpected application database")
            for username, farms in [("alice", ("Orchard", "Grove")), ("bob", ("Meadow",))]:
                user = a.User(username=username, password_hash=a.generate_password_hash("fixture-pass"))
                for name in farms:
                    farm = a.Farm(name=name, owner=user, crop_type="Wheat", center_lat=1, center_lon=2)
                    a.db.session.add(farm)
                    a.db.session.flush()
                    a.db.session.add(a.FieldRecord(farm_id=farm.id, moisture=42, ndvi=.6, advice=f"reading-{name}"))
                    a.db.session.add(a.ScanHistory(farm_id=farm.id, disease="brown_rust", advice=f"[success] scan-{name}"))
            a.db.session.commit()
            cls.ids = {farm.name: farm.id for farm in a.Farm.query.all()}

        cls.statements = []

        @event.listens_for(engine, "before_cursor_execute")
        def record_sql(conn, cursor, statement, parameters, context, executemany):
            cls.statements.append(statement.lower())

    def setUp(self):
        self.alice = self.login("alice")
        self.bob = self.login("bob")
        self.anonymous = self.application.test_client()
        self.engine.reset_mock()
        self.rag.reset_mock()
        self.rag.side_effect = None
        self.rag.return_value = {
            "status": "success",
            "advice": "stub-rag-advice",
            "sources": ["cotton.pdf (p. 2)"],
            "validated": False,
        }
        self.vision.reset_mock()
        self.vision.side_effect = None
        self.grain.reset_mock()
        self.grain.side_effect = None
        self.statements.clear()
        for existing in self.uploads.iterdir():
            if existing.is_dir():
                shutil.rmtree(existing)
            else:
                existing.unlink()

    def csrf_token(self, client):
        page = client.get("/login")
        match = re.search(r'name="csrf_token"\s+value="([^"]+)"', page.text)
        self.assertIsNotNone(match, "Expected csrf_token hidden input on /login")
        return match.group(1)

    def login(self, username):
        client = self.application.test_client()
        token = self.csrf_token(client)
        response = client.post(
            "/login",
            data={"username": username, "password": "fixture-pass", "csrf_token": token},
        )
        self.assertEqual(response.status_code, 302)
        return client

    def assert_no_farm_work(self):
        self.engine.assert_not_called()
        self.rag.assert_not_called()
        self.vision.assert_not_called()
        self.grain.assert_not_called()
        for statement in self.statements:
            self.assertTrue(statement.lstrip().startswith("select"), statement)
            self.assertNotIn("field_record", statement)
            self.assertNotIn("scan_history", statement)
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_named_farm_links_and_readings(self):
        for client, names in [(self.alice, ("Orchard", "Grove")), (self.bob, ("Meadow",))]:
            for selected in names:
                page = client.get("/dashboard", query_string={"farm_id": self.ids[selected]})
                self.assertEqual(page.status_code, 200)
                for name, farm_id in self.ids.items():
                    self.assertEqual(f'href="/dashboard?farm_id={farm_id}"' in page.text, name in names)
                    self.assertEqual(f"reading-{name}" in page.text, name == selected)

    def test_explorer(self):
        for query in ({}, {"lat": "12.3", "lon": "77.4", "crop": "Paddy"}):
            page = self.alice.get("/dashboard", query_string=query)
            self.assertEqual(page.status_code, 200)
            self.assertIn("Satellite Field Explorer", page.text)
            self.assertNotIn("reading-Orchard", page.text)
        self.assertEqual(self.engine.call_args.args, (12.3, 77.4))
        self.assertEqual(self.engine.call_args.kwargs["crop_type"], "Paddy")

    def test_anonymous(self):
        response = self.anonymous.get("/dashboard", query_string={"farm_id": self.ids["Orchard"]})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(urlsplit(response.location).path, "/login")
        self.assert_no_farm_work()

    def test_missing_farm(self):
        page = self.alice.get("/dashboard", query_string={"farm_id": 2**63 - 1})
        self.assertEqual(page.status_code, 404)
        self.assert_no_farm_work()

    def test_other_owner(self):
        for client, foreign in [(self.alice, "Meadow"), (self.bob, "Grove")]:
            page = client.get("/dashboard", query_string={"farm_id": self.ids[foreign]})
            missing = client.get("/dashboard", query_string={"farm_id": 9876})
            self.assertEqual((page.status_code, missing.status_code), (404, 404))
            self.assertEqual(page.data, missing.data)
            self.assertNotIn(foreign, page.text)
        self.assert_no_farm_work()

    def test_explicit_invalid_selectors(self):
        for values in ([""], ["invalid"], ["-1"], ["0"], [str(2**63)], ["9" * 5000], ["1", "1"], ["1", "2"]):
            with self.subTest(selector=values[0][:24], count=len(values)):
                page = self.alice.get("/dashboard", query_string={"farm_id": values})
                self.assertEqual(page.status_code, 400)
        self.assert_no_farm_work()

    def test_latest_api_access(self):
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]

        anon = self.anonymous.get(f"/api/farm/{orchard_id}/latest")
        self.assertEqual(anon.status_code, 401)
        self.assertEqual(anon.get_json(), {"error": "Authentication required"})
        self.assert_no_farm_work()

        missing = self.alice.get("/api/farm/9876/latest")
        foreign = self.alice.get(f"/api/farm/{meadow_id}/latest")
        zero = self.alice.get("/api/farm/0/latest")
        overflow = self.alice.get(f"/api/farm/{2**63}/latest")
        for response in (missing, foreign, zero, overflow):
            self.assertEqual(response.status_code, 404)
        self.assertEqual(foreign.data, missing.data)
        self.assert_no_farm_work()

        owner = self.alice.get(f"/api/farm/{orchard_id}/latest")
        self.assertEqual(owner.status_code, 200)
        payload = owner.get_json()
        self.assertEqual(payload["moisture"], 42)
        self.assertIn("time", payload)

    def test_risk_registry_access(self):
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]

        anon = self.anonymous.get(f"/farm/{orchard_id}/registry")
        self.assertEqual(anon.status_code, 302)
        self.assertEqual(urlsplit(anon.location).path, "/login")
        self.assert_no_farm_work()

        missing = self.alice.get("/farm/9876/registry")
        foreign = self.alice.get(f"/farm/{meadow_id}/registry")
        zero = self.alice.get("/farm/0/registry")
        overflow = self.alice.get(f"/farm/{2**63}/registry")
        for response in (missing, foreign, zero, overflow):
            self.assertEqual(response.status_code, 404)
        self.assertEqual(foreign.data, missing.data)
        self.assert_no_farm_work()

        owner = self.alice.get(f"/farm/{orchard_id}/registry")
        self.assertEqual(owner.status_code, 200)
        self.assertIn("Orchard", owner.text)
        self.assertIn("scan-Orchard", owner.text)
        self.assertNotIn("Meadow", owner.text)
        self.assertNotIn("scan-Meadow", owner.text)

    def test_fusion_scan_access_and_empty_telemetry(self):
        meadow_id = self.ids["Meadow"]
        orchard_id = self.ids["Orchard"]

        def upload(client, farm_id, name="leaf.png", headers=None, content=VALID_PNG):
            return client.post(
                f"/api/farm/{farm_id}/fusion-scan",
                data={"file": (io.BytesIO(content), name)},
                headers=headers or {},
            )

        anon = upload(self.anonymous, orchard_id)
        self.assertEqual(anon.status_code, 401)
        self.assertEqual(anon.get_json(), {"error": "Authentication required"})
        self.assert_no_farm_work()

        missing_csrf = upload(self.alice, orchard_id)
        self.assertEqual(missing_csrf.status_code, 400)
        self.assertEqual(missing_csrf.get_json(), {"error": "Invalid or missing CSRF token"})
        self.assert_no_farm_work()

        alice_headers = {"X-CSRFToken": self.csrf_token(self.alice)}
        bad_ext = upload(self.alice, orchard_id, name="script.txt", headers=alice_headers, content=b"not-an-image")
        self.assertEqual(bad_ext.status_code, 400)
        bad_magic = upload(self.alice, orchard_id, name="fake.png", headers=alice_headers, content=b"not-real-png")
        self.assertEqual(bad_magic.status_code, 400)
        self.assertEqual(list(self.uploads.iterdir()), [])
        self.vision.assert_not_called()
        self.rag.assert_not_called()

        missing = upload(self.alice, 9876, headers=alice_headers)
        foreign = upload(self.alice, meadow_id, headers=alice_headers)
        zero = upload(self.alice, 0, headers=alice_headers)
        overflow = upload(self.alice, 2**63, headers=alice_headers)
        for response in (missing, foreign, zero, overflow):
            self.assertEqual(response.status_code, 404)
        self.assertEqual(foreign.data, missing.data)
        self.assert_no_farm_work()

        a = self.app_module
        with a.app.app_context():
            alice_user = a.User.query.filter_by(username="alice").one()
            empty_farm = a.Farm(name="EmptyPlot", owner=alice_user, crop_type="Wheat", center_lat=1, center_lon=2)
            a.db.session.add(empty_farm)
            a.db.session.commit()
            empty_farm_id = empty_farm.id

        try:
            owner_ok = upload(self.alice, empty_farm_id, name="empty-leaf.png", headers=alice_headers)
            self.assertEqual(owner_ok.status_code, 200)
            self.assertEqual(owner_ok.get_json(), {
                "status": "success",
                "disease": "Brown Rust",
                "confidence": 98.0,
                "advice": "stub-rag-advice",
                "sources": ["cotton.pdf (p. 2)"],
                "validated": False,
            })
            self.vision.assert_called_once()
            self.rag.assert_called_once_with(
                farm_name="EmptyPlot",
                crop_type="Wheat",
                moisture=None,
                ndvi=None,
                disease="brown_rust",
            )

            with a.app.app_context():
                self.assertEqual(a.FieldRecord.query.filter_by(farm_id=empty_farm_id).count(), 0)
                scan = a.ScanHistory.query.filter_by(farm_id=empty_farm_id).one()
                self.assertEqual(scan.disease, "brown_rust")
                self.assertEqual(scan.advice, "[success] stub-rag-advice")
                a.db.session.delete(scan)
                a.db.session.commit()

            # Non-success RAG outcomes are surfaced with explicit status and prefixed in ScanHistory.
            for outcome in ("empty_evidence", "no_store", "provider_error"):
                with self.subTest(outcome=outcome):
                    self.rag.return_value = {
                        "status": outcome,
                        "advice": f"msg-{outcome}",
                        "sources": [],
                        "validated": False,
                    }
                    res = upload(self.alice, empty_farm_id, name=f"{outcome}.png", headers=alice_headers)
                    self.assertEqual(res.status_code, 200)
                    body = res.get_json()
                    self.assertEqual(body["status"], outcome)
                    self.assertFalse(body["validated"])
                    with a.app.app_context():
                        saved = a.ScanHistory.query.filter_by(farm_id=empty_farm_id).one()
                        self.assertEqual(saved.advice, f"[{outcome}] msg-{outcome}")
                        a.db.session.delete(saved)
                        a.db.session.commit()

            # Vision failure returns 502 without invoking RAG or saving a fabricated scan.
            self.rag.reset_mock()
            self.vision.side_effect = RuntimeError("stub vision crash")
            v_fail = upload(self.alice, empty_farm_id, name="bad-vision.png", headers=alice_headers)
            self.assertEqual(v_fail.status_code, 502)
            self.assertEqual(v_fail.get_json()["status"], "vision_error")
            self.assertIsNone(v_fail.get_json()["disease"])
            self.rag.assert_not_called()
            with a.app.app_context():
                self.assertEqual(a.ScanHistory.query.filter_by(farm_id=empty_farm_id).count(), 0)
            self.vision.side_effect = None

            # Commit failure rolls back cleanly with 500 JSON and zero partial persistence.
            with patch.object(a.db.session, "commit", side_effect=RuntimeError("simulated db error")):
                failed = upload(self.alice, empty_farm_id, name="fail-leaf.png", headers=alice_headers)
                self.assertEqual(failed.status_code, 500)
                self.assertEqual(failed.get_json(), {"error": "Failed to save scan record"})

            with a.app.app_context():
                self.assertEqual(a.FieldRecord.query.filter_by(farm_id=empty_farm_id).count(), 0)
                self.assertEqual(a.ScanHistory.query.filter_by(farm_id=empty_farm_id).count(), 0)
        finally:
            with a.app.app_context():
                leftover = a.db.session.get(a.Farm, empty_farm_id)
                if leftover is not None:
                    a.db.session.delete(leftover)
                    a.db.session.commit()

    def test_session_hardening_csrf_and_auth_errors(self):
        cfg = self.application.config
        self.assertTrue(cfg["SESSION_COOKIE_HTTPONLY"])
        self.assertEqual(cfg["SESSION_COOKIE_SAMESITE"], "Lax")
        self.assertFalse(cfg["SESSION_COOKIE_SECURE"])

        # GET /logout is rejected; POST /logout requires CSRF and clears session.
        self.assertEqual(self.alice.get("/logout").status_code, 405)
        self.assertEqual(self.alice.post("/logout").status_code, 400)
        with self.alice.session_transaction() as sess:
            self.assertIn("_user_id", sess)
        token = self.csrf_token(self.alice)
        logged_out = self.alice.post("/logout", data={"csrf_token": token})
        self.assertEqual(logged_out.status_code, 302)
        self.assertEqual(urlsplit(logged_out.location).path, "/")
        with self.alice.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)
            self.assertNotIn("csrf_token", sess)

        # Auth forms render HTML errors (not raw JSON) and reject missing CSRF.
        anon = self.application.test_client()
        self.assertEqual(anon.post("/login", data={"username": "alice", "password": "wrong"}).status_code, 400)
        login_token = self.csrf_token(anon)
        bad_login = anon.post(
            "/login",
            data={"username": "alice", "password": "wrong", "csrf_token": login_token},
        )
        self.assertEqual(bad_login.status_code, 401)
        self.assertIn("text/html", bad_login.content_type)
        self.assertIn("Invalid username or password.", bad_login.text)

        dup_reg = anon.post(
            "/register",
            data={"username": "alice", "password": "fixture-pass", "csrf_token": login_token},
        )
        self.assertEqual(dup_reg.status_code, 400)
        self.assertIn("text/html", dup_reg.content_type)
        self.assertIn("Username already exists!", dup_reg.text)

        # Username > 80 chars and password < 8 chars rejected.
        long_user = anon.post(
            "/register",
            data={"username": "u" * 81, "password": "valid-password", "csrf_token": login_token},
        )
        self.assertEqual(long_user.status_code, 400)
        short_pw = anon.post(
            "/register",
            data={"username": "newbie", "password": "short", "csrf_token": login_token},
        )
        self.assertEqual(short_pw.status_code, 400)

        # Non-ASCII CSRF token returns 400 (never 500).
        non_ascii_csrf = anon.post(
            "/login",
            data={"username": "alice", "password": "wrong", "csrf_token": "é-non-ascii-token"},
        )
        self.assertEqual(non_ascii_csrf.status_code, 400)

        # Login rotates CSRF token; register creates + rotates CSRF token and logs in.
        pre_login_tok = self.csrf_token(anon)
        ok_login = anon.post(
            "/login",
            data={"username": "alice", "password": "fixture-pass", "csrf_token": pre_login_tok},
        )
        self.assertEqual(ok_login.status_code, 302)
        with anon.session_transaction() as sess:
            self.assertNotEqual(sess.get("csrf_token"), pre_login_tok)
            self.assertTrue(sess.get("csrf_token"))

        reg_client = self.application.test_client()
        pre_reg_tok = self.csrf_token(reg_client)
        a = self.app_module
        try:
            reg_ok = reg_client.post(
                "/register",
                data={"username": "charlie", "password": "strong-password-1", "csrf_token": pre_reg_tok},
            )
            self.assertEqual(reg_ok.status_code, 302)
            with reg_client.session_transaction() as sess:
                self.assertIn("_user_id", sess)
                self.assertNotEqual(sess.get("csrf_token"), pre_reg_tok)
        finally:
            with a.app.app_context():
                c_user = a.User.query.filter_by(username="charlie").first()
                if c_user is not None:
                    a.db.session.delete(c_user)
                    a.db.session.commit()

        # Malformed load_user IDs return None safely.
        for bad_uid in (True, False, "not-a-number", "0", "-1", str(2**63), None):
            with self.subTest(bad_uid=bad_uid):
                self.assertIsNone(a.load_user(bad_uid))

    def test_add_farm_validation_and_counts(self):
        # Anonymous rejected before creating anything.
        anon = self.application.test_client()
        anon_tok = self.csrf_token(anon)
        resp = anon.post("/add-farm", data={"farm_name": "Nope", "crop_type": "Wheat", "lat": "1", "lon": "2", "csrf_token": anon_tok})
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(urlsplit(resp.location).path, "/login")

        # Missing CSRF rejected.
        self.assertEqual(self.alice.post("/add-farm", data={"farm_name": "NoCSRF", "crop_type": "Wheat", "lat": "1", "lon": "2"}).status_code, 400)

        tok = self.csrf_token(self.alice)
        a = self.app_module
        with a.app.app_context():
            before_count = a.Farm.query.count()

        bad_cases = [
            {"farm_name": "   ", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4"},
            {"farm_name": "x" * 101, "crop_type": "Wheat", "lat": "16.3", "lon": "80.4"},
            {"farm_name": "BadCrop", "crop_type": "MarsCorn", "lat": "16.3", "lon": "80.4"},
            {"farm_name": "BadLat", "crop_type": "Wheat", "lat": "abc", "lon": "80.4"},
            {"farm_name": "NaNLat", "crop_type": "Wheat", "lat": "nan", "lon": "80.4"},
            {"farm_name": "InfLon", "crop_type": "Wheat", "lat": "16.3", "lon": "inf"},
            {"farm_name": "RangeLat", "crop_type": "Wheat", "lat": "91", "lon": "80.4"},
            {"farm_name": "RangeLon", "crop_type": "Wheat", "lat": "16.3", "lon": "-181"},
            {"farm_name": "BadJSON", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": "{bad"},
            {"farm_name": "BadGeo", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"type":"Point"}'},
            {"farm_name": "EmptyGeo", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"type":"Polygon","coordinates":[]}'},
            {"farm_name": "EmptyFeat", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"type":"Feature","geometry":{"type":"Polygon","coordinates":[]}}'},
            {"farm_name": "NaNGeo", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"type":"Polygon","coordinates":[[[NaN,0],[1,0],[1,1],[0,0]]]}'},
            {"farm_name": "InfGeo", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"type":"Polygon","coordinates":[[[Infinity,0],[1,0],[1,1],[0,0]]]}'},
            {"farm_name": "Deep48K", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": "[" * 24000 + "]" * 24000},
            {"farm_name": "Deep8K", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"a":' * 8000 + '1' + '}' * 8000},
            {"farm_name": "HugeGeo", "crop_type": "Wheat", "lat": "16.3", "lon": "80.4", "boundary": '{"type":"Polygon","pad":"' + ('a' * 51000) + '"}'},
        ]
        for payload in bad_cases:
            with self.subTest(farm_name=payload["farm_name"][:12]):
                res = self.alice.post("/add-farm", data={**payload, "csrf_token": tok})
                self.assertEqual(res.status_code, 400)

        with a.app.app_context():
            self.assertEqual(a.Farm.query.count(), before_count)

        # Valid registration succeeds, stores normalized GeoJSON, updates counts, and escapes attribute.
        valid_boundary = '{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[0,0],[1,0],[1,1],[0,0]]]}, "properties": {"note": "x\'y"}}'
        ok = self.alice.post("/add-farm", data={
            "farm_name": "  South Plot  ",
            "crop_type": "Cotton",
            "lat": "21.1458",
            "lon": "79.0882",
            "boundary": valid_boundary,
            "csrf_token": tok,
        })
        self.assertEqual(ok.status_code, 302)
        new_id = int(ok.location.split("farm_id=")[-1])
        try:
            with a.app.app_context():
                created = a.db.session.get(a.Farm, new_id)
                self.assertEqual(created.name, "South Plot")
                self.assertEqual(created.owner.username, "alice")
                self.assertIsNotNone(created.boundary_coords)

            home = self.alice.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("My Registered Farms (3)", home.text)

            dash = self.alice.get(f"/dashboard?farm_id={new_id}")
            self.assertEqual(dash.status_code, 200)
            self.assertIn("3 Farms", dash.text)
            # Confirm double-quoted attribute is HTML-escaped (no raw unescaped quotes from GeoJSON)
            self.assertIn('id="farm-boundary-data" value="{&#34;type&#34;:', dash.text)
        finally:
            with a.app.app_context():
                created = a.db.session.get(a.Farm, new_id)
                if created:
                    a.db.session.delete(created)
                    a.db.session.commit()

    def test_rename_farm_access_and_validation(self):
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]
        a = self.app_module

        # Anonymous rejected.
        anon = self.application.test_client()
        anon_tok = self.csrf_token(anon)
        resp = anon.post(f"/farm/{orchard_id}/rename", data={"farm_name": "Hijack", "csrf_token": anon_tok})
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(urlsplit(resp.location).path, "/login")

        # Missing CSRF rejected.
        self.assertEqual(self.alice.post(f"/farm/{orchard_id}/rename", data={"farm_name": "NoCSRF"}).status_code, 400)

        tok = self.csrf_token(self.alice)
        missing = self.alice.post("/farm/9876/rename", data={"farm_name": "New", "csrf_token": tok})
        foreign = self.alice.post(f"/farm/{meadow_id}/rename", data={"farm_name": "New", "csrf_token": tok})
        zero = self.alice.post("/farm/0/rename", data={"farm_name": "New", "csrf_token": tok})
        overflow = self.alice.post(f"/farm/{2**63}/rename", data={"farm_name": "New", "csrf_token": tok})
        for r in (missing, foreign, zero, overflow):
            self.assertEqual(r.status_code, 404)
        self.assertEqual(foreign.data, missing.data)

        for bad_name in ("", "   ", "x" * 101):
            with self.subTest(bad_name_len=len(bad_name)):
                r = self.alice.post(f"/farm/{orchard_id}/rename", data={"farm_name": bad_name, "csrf_token": tok})
                self.assertEqual(r.status_code, 400)

        with a.app.app_context():
            self.assertEqual(a.db.session.get(a.Farm, orchard_id).name, "Orchard")
            self.assertEqual(a.db.session.get(a.Farm, meadow_id).name, "Meadow")

        try:
            ok = self.alice.post(
                f"/farm/{orchard_id}/rename",
                data={"farm_name": "  Renamed Orchard  ", "csrf_token": tok},
            )
            self.assertEqual(ok.status_code, 302)
            self.assertEqual(ok.location, f"/dashboard?farm_id={orchard_id}")
            dash = self.alice.get(f"/dashboard?farm_id={orchard_id}")
            self.assertEqual(dash.status_code, 200)
            self.assertIn("Renamed Orchard", dash.text)
            home = self.alice.get("/")
            self.assertIn("Renamed Orchard", home.text)
        finally:
            with a.app.app_context():
                farm = a.db.session.get(a.Farm, orchard_id)
                farm.name = "Orchard"
                a.db.session.commit()

    def test_sensor_api_auth_validation_and_index(self):
        a = self.app_module
        orchard_id = self.ids["Orchard"]

        # Indexes and foreign_keys pragma exist on disposable DB created by init_db().
        with a.app.app_context():
            fk = a.db.session.execute(a.db.text("PRAGMA foreign_keys")).scalar()
            self.assertEqual(fk, 1)
            indexes = {row[1] for row in a.db.session.execute(a.db.text("PRAGMA index_list('field_record')")).all()}
            self.assertIn("ix_field_record_farm_ts", indexes)
            scan_indexes = {row[1] for row in a.db.session.execute(a.db.text("PRAGMA index_list('scan_history')")).all()}
            self.assertIn("ix_scan_history_farm_ts", scan_indexes)

        # Fail closed (503) when SENSOR_API_KEY is not configured.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SENSOR_API_KEY", None)
            self.assertEqual(self.anonymous.get("/api/farms/active").status_code, 503)
            self.assertEqual(self.anonymous.post("/api/sensor/upload", json={"farm_id": orchard_id, "moisture": 50, "ndvi": 0.6}).status_code, 503)

        with patch.dict(os.environ, {"SENSOR_API_KEY": "test-sensor-secret"}, clear=False):
            # Missing, wrong, or non-ASCII token rejected (401, never 500).
            for headers in ({}, {"X-Sensor-Token": "wrong"}, {"X-Sensor-Token": "tökén-ñ"}):
                self.assertEqual(self.anonymous.get("/api/farms/active", headers=headers).status_code, 401)
                self.assertEqual(self.anonymous.post("/api/sensor/upload", json={"farm_id": orchard_id, "moisture": 50, "ndvi": 0.6}, headers=headers).status_code, 401)

            good = {"X-Sensor-Token": "test-sensor-secret"}
            active = self.anonymous.get("/api/farms/active", headers=good)
            self.assertEqual(active.status_code, 200)
            self.assertEqual(set(active.get_json()), set(self.ids.values()))

            # Invalid payloads rejected (400) with zero DB writes.
            with a.app.app_context():
                before = a.FieldRecord.query.count()

            bad_json = self.anonymous.post("/api/sensor/upload", data="not-json", content_type="text/plain", headers=good)
            self.assertEqual(bad_json.status_code, 400)

            bad_payloads = [
                {"farm_id": True, "moisture": 50, "ndvi": 0.6},
                {"farm_id": "1", "moisture": 50, "ndvi": 0.6},
                {"farm_id": 0, "moisture": 50, "ndvi": 0.6},
                {"farm_id": 2**63, "moisture": 50, "ndvi": 0.6},
                {"farm_id": orchard_id, "moisture": -1, "ndvi": 0.6},
                {"farm_id": orchard_id, "moisture": 101, "ndvi": 0.6},
                {"farm_id": orchard_id, "moisture": True, "ndvi": 0.6},
                {"farm_id": orchard_id, "moisture": 50, "ndvi": -1.1},
                {"farm_id": orchard_id, "moisture": 50, "ndvi": 1.1},
                {"farm_id": orchard_id, "moisture": 50, "ndvi": False},
            ]
            for payload in bad_payloads:
                with self.subTest(payload=payload):
                    self.assertEqual(self.anonymous.post("/api/sensor/upload", json=payload, headers=good).status_code, 400)

            # Missing farm returns 404.
            self.assertEqual(self.anonymous.post("/api/sensor/upload", json={"farm_id": 9876, "moisture": 50, "ndvi": 0.6}, headers=good).status_code, 404)

            with a.app.app_context():
                self.assertEqual(a.FieldRecord.query.count(), before)

            # Valid upload succeeds and labels row as simulated telemetry.
            ok = self.anonymous.post("/api/sensor/upload", json={"farm_id": orchard_id, "moisture": 44.5, "ndvi": 0.72}, headers=good)
            self.assertEqual(ok.status_code, 200)
            with a.app.app_context():
                latest = a.FieldRecord.query.filter_by(farm_id=orchard_id).order_by(a.FieldRecord.id.desc()).first()
                self.assertEqual(latest.moisture, 44.5)
                self.assertEqual(latest.ndvi, 0.72)
                self.assertIn("Simulated", latest.advice)
                a.db.session.delete(latest)
                a.db.session.commit()

    def test_upload_validation_isolation_and_grain_check(self):
        fake_uuid_img = f"/uploads/{'a' * 32}.png"
        for path in ("/disease-check", "/grain-check", fake_uuid_img):
            resp = self.anonymous.get(path)
            self.assertEqual(resp.status_code, 302)
            self.assertEqual(urlsplit(resp.location).path, "/login")

        tok = self.csrf_token(self.alice)

        # Reject invalid extension, spoofed magic bytes, truncated PNG, and format mismatch.
        truncated_png = VALID_PNG[:16]
        for route in ("/disease-check", "/grain-check"):
            bad_ext = self.alice.post(route, data={"csrf_token": tok, "file": (io.BytesIO(b"x"), "evil.html")})
            self.assertEqual(bad_ext.status_code, 400)
            bad_hdr = self.alice.post(route, data={"csrf_token": tok, "file": (io.BytesIO(b"not-png"), "fake.png")})
            self.assertEqual(bad_hdr.status_code, 400)
            trunc = self.alice.post(route, data={"csrf_token": tok, "file": (io.BytesIO(truncated_png), "trunc.png")})
            self.assertEqual(trunc.status_code, 400)
            mismatch = self.alice.post(route, data={"csrf_token": tok, "file": (io.BytesIO(VALID_PNG), "wrong.jpg")})
            self.assertEqual(mismatch.status_code, 400)
        self.assertEqual(list(self.uploads.iterdir()), [])

        # Traversal-like filename is sanitized to a UUID inside Alice's private folder.
        d_resp = self.alice.post(
            "/disease-check",
            data={"csrf_token": tok, "file": (io.BytesIO(VALID_PNG), "../../escape.png")},
        )
        self.assertEqual(d_resp.status_code, 200)
        match = re.search(r'src="(/uploads/[0-9a-f]{32}\.png)"', d_resp.text)
        self.assertIsNotNone(match, d_resp.text[:300])
        alice_img_url = match.group(1)

        # Owner can read own image with nosniff; Bob and traversal paths get 404 identically to missing UUID.
        with self.alice.get(alice_img_url) as alice_img:
            self.assertEqual(alice_img.status_code, 200)
            self.assertEqual(alice_img.headers.get("X-Content-Type-Options"), "nosniff")
        bob_img = self.bob.get(alice_img_url)
        missing_img = self.bob.get(fake_uuid_img)
        self.assertEqual((bob_img.status_code, missing_img.status_code), (404, 404))
        self.assertEqual(bob_img.data, missing_img.data)
        self.assertEqual(self.alice.get("/uploads/../../app.py").status_code, 404)

        # Grain check passes unique output_path per request and renders /uploads/<uuid>.jpg (no broken static path).
        output_paths = []
        for _ in range(2):
            g_resp = self.alice.post(
                "/grain-check",
                data={"csrf_token": tok, "file": (io.BytesIO(VALID_PNG), "grain.png")},
            )
            self.assertEqual(g_resp.status_code, 200)
            g_match = re.search(r'src="(/uploads/[0-9a-f]{32}\.jpg)"', g_resp.text)
            self.assertIsNotNone(g_match, g_resp.text[:300])
            self.assertNotIn("annotated_result.jpg", g_resp.text)
            output_paths.append(self.grain.call_args.kwargs["output_path"])
        self.assertNotEqual(output_paths[0], output_paths[1])
        self.assertTrue(all(Path(p).resolve().is_relative_to(self.uploads) for p in output_paths))

        # Model RuntimeError returns HTTP 502 with generic role="alert" error (no raw exception, no green success card).
        self.grain.side_effect = RuntimeError("stub yolo load failure")
        g_err = self.alice.post(
            "/grain-check",
            data={"csrf_token": tok, "file": (io.BytesIO(VALID_PNG), "grain.png")},
        )
        self.assertEqual(g_err.status_code, 502)
        self.assertIn('role="alert"', g_err.text)
        self.assertNotIn("stub yolo load failure", g_err.text)
        self.assertNotIn("Quality Report", g_err.text)
        self.assertNotIn("Analysis Complete", g_err.text)

    def test_explorer_validation_and_non_wheat_fusion_scan(self):
        # Invalid Explorer parameters return 400 with zero engine/RAG calls.
        bad_queries = [
            {"lat": "abc", "lon": "77.4"},
            {"lat": "nan", "lon": "77.4"},
            {"lat": "inf", "lon": "77.4"},
            {"lat": "91", "lon": "77.4"},
            {"lat": "12.3", "lon": "-181"},
            {"lat": "12.3", "lon": "77.4", "crop": "MarsCorn"},
        ]
        for query in bad_queries:
            with self.subTest(query=query):
                res = self.alice.get("/dashboard", query_string=query)
                self.assertEqual(res.status_code, 400)
        self.assert_no_farm_work()

        # Valid Explorer renders without calling RAG/Groq.
        ok = self.alice.get("/dashboard", query_string={"lat": "12.3", "lon": "77.4", "crop": "Paddy"})
        self.assertEqual(ok.status_code, 200)
        self.rag.assert_not_called()

        # Non-Wheat farm fusion_scan returns 422 unsupported_crop without calling vision/RAG.
        a = self.app_module
        with a.app.app_context():
            alice_user = a.User.query.filter_by(username="alice").one()
            paddy = a.Farm(name="PaddyPlot", owner=alice_user, crop_type="Paddy", center_lat=1, center_lon=2)
            a.db.session.add(paddy)
            a.db.session.commit()
            paddy_id = paddy.id
        try:
            headers = {"X-CSRFToken": self.csrf_token(self.alice)}
            res = self.alice.post(
                f"/api/farm/{paddy_id}/fusion-scan",
                data={"file": (io.BytesIO(VALID_PNG), "leaf.png")},
                headers=headers,
            )
            self.assertEqual(res.status_code, 422)
            self.assertEqual(res.get_json()["status"], "unsupported_crop")
            self.vision.assert_not_called()
            self.rag.assert_not_called()

            # Once Paddy model checkpoint is available, Paddy fusion scan runs cleanly.
            with patch.object(self.model_available, "side_effect", lambda c: c in {"Wheat", "Paddy"}):
                ok_paddy = self.alice.post(
                    f"/api/farm/{paddy_id}/fusion-scan",
                    data={"file": (io.BytesIO(VALID_PNG), "leaf.png")},
                    headers=headers,
                )
            self.assertEqual(ok_paddy.status_code, 200)
            self.vision.assert_called_once()
            self.assertEqual(self.vision.call_args[0][1], "Paddy")
        finally:
            with a.app.app_context():
                paddy = a.db.session.get(a.Farm, paddy_id)
                if paddy is not None:
                    a.db.session.delete(paddy)
                    a.db.session.commit()

    def test_step7_template_provenance_and_safe_dom(self):
        a = self.app_module
        orchard_id = self.ids["Orchard"]
        temp_ids = []
        with a.app.app_context():
            for disease, advice in (
                ("brown_rust", "[success] grounded-msg"),
                ("brown_rust", "[empty_evidence] empty-msg"),
                ("brown_rust", "[no_store] store-msg"),
                ("brown_rust", "[provider_error] provider-msg"),
                ("brown_rust", "legacy-unprefixed-msg"),
                (None, "[future_status] unknown-prefix-msg"),
            ):
                row = a.ScanHistory(farm_id=orchard_id, disease=disease, advice=advice)
                a.db.session.add(row)
                a.db.session.flush()
                temp_ids.append(row.id)
            a.db.session.commit()

        try:
            reg = self.alice.get(f"/farm/{orchard_id}/registry")
            self.assertEqual(reg.status_code, 200)
            for badge in (
                "No KB Evidence",
                "KB Unavailable",
                "AI Provider Unavailable",
                "KB-Grounded (Unvalidated)",
                "Legacy / Unclassified",
            ):
                self.assertIn(badge, reg.text)
            for prefix in ("[success]", "[empty_evidence]", "[no_store]", "[provider_error]"):
                self.assertNotIn(prefix, reg.text)
            for body in (
                "grounded-msg",
                "empty-msg",
                "store-msg",
                "provider-msg",
                "legacy-unprefixed-msg",
                "unknown-prefix-msg",
            ):
                self.assertIn(body, reg.text)
            self.assertIn("not agriculturally validated", reg.text.lower())
        finally:
            with a.app.app_context():
                for row_id in temp_ids:
                    row = a.db.session.get(a.ScanHistory, row_id)
                    if row is not None:
                        a.db.session.delete(row)
                a.db.session.commit()

        dash = self.alice.get("/dashboard", query_string={"farm_id": orchard_id})
        self.assertEqual(dash.status_code, 200)
        dash_lower = dash.text.lower()
        self.assertIn("simulated telemetry", dash_lower)
        self.assertIn("baseline estimates", dash_lower)
        self.assertIn("not agriculturally validated", dash_lower)
        for sink in ("innerHTML", "outerHTML", "document.write", "insertAdjacentHTML"):
            self.assertNotIn(sink, dash.text)

    def test_sowing_date_routes_and_forecast_migration(self):
        a = self.app_module
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]
        tok = self.csrf_token(self.alice)

        valid_date = (date.today() - timedelta(days=30)).isoformat()
        updated_date = (date.today() - timedelta(days=45)).isoformat()
        future_date = (date.today() + timedelta(days=2)).isoformat()
        too_old_date = (date.today() - timedelta(days=800)).isoformat()

        # 1) POST /add-farm validates optional sowing_date.
        with a.app.app_context():
            before_count = a.Farm.query.count()

        for bad_date in (future_date, too_old_date, "not-a-date", "2026-13-45"):
            with self.subTest(add_farm_sowing_date=bad_date):
                res = self.alice.post(
                    "/add-farm",
                    data={
                        "farm_name": "BadSowing",
                        "crop_type": "Wheat",
                        "lat": "16.3",
                        "lon": "80.4",
                        "sowing_date": bad_date,
                        "csrf_token": tok,
                    },
                )
                self.assertEqual(res.status_code, 400)

        with a.app.app_context():
            self.assertEqual(a.Farm.query.count(), before_count)

        created_ids = []
        try:
            ok_with_date = self.alice.post(
                "/add-farm",
                data={
                    "farm_name": "Dated Plot",
                    "crop_type": "Wheat",
                    "lat": "16.3",
                    "lon": "80.4",
                    "sowing_date": valid_date,
                    "csrf_token": tok,
                },
            )
            self.assertEqual(ok_with_date.status_code, 302)
            dated_id = int(ok_with_date.location.split("farm_id=")[-1])
            created_ids.append(dated_id)

            ok_blank = self.alice.post(
                "/add-farm",
                data={
                    "farm_name": "Blank Date Plot",
                    "crop_type": "Wheat",
                    "lat": "16.3",
                    "lon": "80.4",
                    "sowing_date": "",
                    "csrf_token": tok,
                },
            )
            self.assertEqual(ok_blank.status_code, 302)
            blank_id = int(ok_blank.location.split("farm_id=")[-1])
            created_ids.append(blank_id)

            with a.app.app_context():
                self.assertEqual(a.db.session.get(a.Farm, dated_id).sowing_date.isoformat(), valid_date)
                self.assertIsNone(a.db.session.get(a.Farm, blank_id).sowing_date)

            dash_dated = self.alice.get("/dashboard", query_string={"farm_id": dated_id})
            self.assertEqual(dash_dated.status_code, 200)
            self.assertIn(valid_date, dash_dated.text)

            dash_blank = self.alice.get("/dashboard", query_string={"farm_id": blank_id})
            self.assertEqual(dash_blank.status_code, 200)
            self.assertIn("Default baseline (2026-01-15)", dash_blank.text)
        finally:
            with a.app.app_context():
                for fid in created_ids:
                    farm = a.db.session.get(a.Farm, fid)
                    if farm is not None:
                        a.db.session.delete(farm)
                a.db.session.commit()

        # 2) POST /farm/<id>/sowing-date access control, CSRF, validation, update, and clear.
        anon = self.application.test_client()
        anon_tok = self.csrf_token(anon)
        anon_resp = anon.post(
            f"/farm/{orchard_id}/sowing-date",
            data={"sowing_date": updated_date, "csrf_token": anon_tok},
        )
        self.assertEqual(anon_resp.status_code, 302)
        self.assertEqual(urlsplit(anon_resp.location).path, "/login")

        missing_csrf = self.alice.post(
            f"/farm/{orchard_id}/sowing-date",
            data={"sowing_date": updated_date},
        )
        self.assertEqual(missing_csrf.status_code, 400)

        missing = self.alice.post("/farm/9876/sowing-date", data={"sowing_date": updated_date, "csrf_token": tok})
        foreign = self.alice.post(f"/farm/{meadow_id}/sowing-date", data={"sowing_date": updated_date, "csrf_token": tok})
        zero = self.alice.post("/farm/0/sowing-date", data={"sowing_date": updated_date, "csrf_token": tok})
        overflow = self.alice.post(f"/farm/{2**63}/sowing-date", data={"sowing_date": updated_date, "csrf_token": tok})
        for r in (missing, foreign, zero, overflow):
            self.assertEqual(r.status_code, 404)
        self.assertEqual(foreign.data, missing.data)

        for bad_date in (future_date, too_old_date, "bad-date"):
            with self.subTest(update_sowing_date=bad_date):
                r = self.alice.post(
                    f"/farm/{orchard_id}/sowing-date",
                    data={"sowing_date": bad_date, "csrf_token": tok},
                )
                self.assertEqual(r.status_code, 400)

        with a.app.app_context():
            original_sowing_date = a.db.session.get(a.Farm, orchard_id).sowing_date

        try:
            upd = self.alice.post(
                f"/farm/{orchard_id}/sowing-date",
                data={"sowing_date": updated_date, "csrf_token": tok},
            )
            self.assertEqual(upd.status_code, 302)
            self.assertEqual(upd.location, f"/dashboard?farm_id={orchard_id}")
            with a.app.app_context():
                self.assertEqual(a.db.session.get(a.Farm, orchard_id).sowing_date.isoformat(), updated_date)

            dash_upd = self.alice.get("/dashboard", query_string={"farm_id": orchard_id})
            self.assertEqual(dash_upd.status_code, 200)
            self.assertIn(updated_date, dash_upd.text)

            clr = self.alice.post(
                f"/farm/{orchard_id}/sowing-date",
                data={"sowing_date": "", "csrf_token": tok},
            )
            self.assertEqual(clr.status_code, 302)
            self.assertEqual(clr.location, f"/dashboard?farm_id={orchard_id}")
            with a.app.app_context():
                self.assertIsNone(a.db.session.get(a.Farm, orchard_id).sowing_date)

            dash_clr = self.alice.get("/dashboard", query_string={"farm_id": orchard_id})
            self.assertEqual(dash_clr.status_code, 200)
            self.assertIn("Default baseline (2026-01-15)", dash_clr.text)
        finally:
            with a.app.app_context():
                orchard = a.db.session.get(a.Farm, orchard_id)
                orchard.sowing_date = original_sowing_date
                a.db.session.commit()

        # 3) Dashboard renders forecast alerts safely (auto-escaping HTML/script).
        try:
            self.engine.return_value.fetch_forecast_alerts.return_value = {
                "available": True,
                "alerts": [
                    {
                        "date": "2026-12-28",
                        "type": "danger",
                        "title": "Heat <Stress>",
                        "message": "<script>alert('xss')</script> extreme heat",
                    }
                ],
            }
            dash_alert = self.alice.get("/dashboard", query_string={"farm_id": orchard_id})
            self.assertEqual(dash_alert.status_code, 200)
            self.assertIn("2026-12-28", dash_alert.text)
            self.assertIn("Heat &lt;Stress&gt;", dash_alert.text)
            self.assertNotIn("<script>alert('xss')</script>", dash_alert.text)
            self.assertIn("&lt;script&gt;", dash_alert.text)
            for sink in ("innerHTML", "outerHTML", "document.write", "insertAdjacentHTML"):
                self.assertNotIn(sink, dash_alert.text)

            self.engine.return_value.fetch_forecast_alerts.return_value = {"available": True, "alerts": []}
            dash_empty = self.alice.get("/dashboard", query_string={"farm_id": orchard_id})
            self.assertEqual(dash_empty.status_code, 200)
            self.assertIn("No severe weather alerts in the next 5 days.", dash_empty.text)

            self.engine.return_value.fetch_forecast_alerts.return_value = {"available": False, "alerts": []}
            dash_unavail = self.alice.get("/dashboard", query_string={"farm_id": orchard_id})
            self.assertEqual(dash_unavail.status_code, 200)
            self.assertIn("5-day forecast unavailable", dash_unavail.text)
        finally:
            self.engine.return_value.fetch_forecast_alerts.return_value = {"available": False, "alerts": []}

        # 4) init_db() idempotently migrates a legacy farm table lacking sowing_date.
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str).resolve()
            shutil.copyfile(repo / "app.py", tmp_root / "app.py")
            shutil.copytree(repo / "templates", tmp_root / "templates")
            tmp_instance = tmp_root / "instance"
            tmp_instance.mkdir()
            tmp_db = tmp_instance / "cropecho.db"

            conn = _REAL_SQLITE_CONNECT(tmp_db)
            try:
                conn.execute(
                    "CREATE TABLE user (id INTEGER PRIMARY KEY, username VARCHAR(80) NOT NULL UNIQUE, password_hash VARCHAR(256) NOT NULL)"
                )
                conn.execute(
                    """
                    CREATE TABLE farm (
                        id INTEGER PRIMARY KEY,
                        name VARCHAR(100) NOT NULL,
                        crop_type VARCHAR(50),
                        boundary_coords TEXT,
                        center_lat FLOAT NOT NULL,
                        center_lon FLOAT NOT NULL,
                        user_id INTEGER NOT NULL,
                        FOREIGN KEY(user_id) REFERENCES user (id) ON DELETE CASCADE
                    )
                    """
                )
                conn.execute("INSERT INTO user (id, username, password_hash) VALUES (1, 'legacy', 'hash')")
                conn.execute(
                    "INSERT INTO farm (id, name, crop_type, boundary_coords, center_lat, center_lon, user_id) VALUES (1, 'LegacyPlot', 'Wheat', NULL, 16.3, 80.4, 1)"
                )
                conn.commit()
            finally:
                conn.close()

            def tmp_connect(path, *args, **kwargs):
                if Path(path).resolve() != tmp_db:
                    raise AssertionError("SQLite destination outside the migration test instance")
                return _REAL_SQLITE_CONNECT(path, *args, **kwargs)

            with (
                chdir(tmp_root),
                patch.dict(os.environ, {"SECRET_KEY": "migration-fixture"}, clear=True),
                patch.object(sqlite3.dbapi2, "connect", tmp_connect),
            ):
                mig_spec = importlib.util.spec_from_file_location("migration_fixture", tmp_root / "app.py")
                mig_mod = importlib.util.module_from_spec(mig_spec)
                mig_spec.loader.exec_module(mig_mod)
                try:
                    mig_mod.init_db()
                    mig_mod.init_db()  # Idempotent second call must not raise.
                    with mig_mod.app.app_context():
                        cols = [row[1] for row in mig_mod.db.session.execute(mig_mod.db.text("PRAGMA table_info('farm')")).all()]
                        self.assertIn("sowing_date", cols)
                        row = mig_mod.db.session.execute(mig_mod.db.text("SELECT name, sowing_date FROM farm WHERE id = 1")).one()
                        self.assertEqual(row[0], "LegacyPlot")
                        self.assertIsNone(row[1])
                finally:
                    with mig_mod.app.app_context():
                        mig_mod.db.engine.dispose()

    def test_satellite_ndvi_routes_isolation_and_cooldown(self):
        import json as _json

        a = self.app_module
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]
        tok = self.csrf_token(self.alice)
        headers = {"X-CSRFToken": tok}

        # Anonymous blocked (401)
        self.assertEqual(self.anonymous.get(f"/api/farm/{orchard_id}/ndvi").status_code, 401)
        self.assertEqual(self.anonymous.post(f"/api/farm/{orchard_id}/ndvi/sync").status_code, 401)
        self.assertEqual(self.anonymous.get(f"/api/farm/{orchard_id}/ndvi-tile/scene1/14/1/1.png").status_code, 401)

        # Missing CSRF blocked (400)
        self.assertEqual(self.alice.post(f"/api/farm/{orchard_id}/ndvi/sync").status_code, 400)

        # Foreign & missing farms blocked identically (404)
        self.assertEqual(self.alice.get(f"/api/farm/{meadow_id}/ndvi").status_code, 404)
        self.assertEqual(self.alice.post(f"/api/farm/{meadow_id}/ndvi/sync", headers=headers).status_code, 404)
        self.assertEqual(self.alice.get(f"/api/farm/{meadow_id}/ndvi-tile/scene1/14/1/1.png").status_code, 404)

        # Missing AGRO_API_KEY -> 503
        with patch.object(a, "AGRO_API_KEY", None):
            self.assertEqual(self.alice.post(f"/api/farm/{orchard_id}/ndvi/sync", headers=headers).status_code, 503)

        secret = "SECRET_AGRO_KEY_NEVER_LEAK"
        small_geo = _json.dumps({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[[75.85, 30.90], [75.8505, 30.90], [75.8505, 30.9005], [75.85, 30.9005], [75.85, 30.90]]]},
        })
        big_geo = _json.dumps({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[[75.85, 30.90], [75.852, 30.90], [75.852, 30.902], [75.85, 30.902], [75.85, 30.90]]]},
        })

        with patch.object(a, "AGRO_API_KEY", secret):
            # No boundary -> 400
            r_nob = self.alice.post(f"/api/farm/{orchard_id}/ndvi/sync", headers=headers)
            self.assertEqual(r_nob.status_code, 400)
            self.assertEqual(r_nob.get_json()["status"], "no_boundary")

            # Smallholder < 1 ha -> 422 too_small without calling provider
            with a.app.app_context():
                orch = a.db.session.get(a.Farm, orchard_id)
                orch.boundary_coords = small_geo
                a.db.session.commit()
            try:
                with patch.object(a.satellite_service, "register_polygon") as m_reg:
                    r_small = self.alice.post(f"/api/farm/{orchard_id}/ndvi/sync", headers=headers)
                self.assertEqual(r_small.status_code, 422)
                self.assertEqual(r_small.get_json()["status"], "too_small")
                m_reg.assert_not_called()

                # Valid > 1 ha boundary -> sync succeeds, dashboard displays Real Sentinel-2, cooldown active
                with a.app.app_context():
                    orch = a.db.session.get(a.Farm, orchard_id)
                    orch.boundary_coords = big_geo
                    a.db.session.commit()

                mock_obs = [{
                    "scene_date": date(2026, 12, 20),
                    "source": "s2",
                    "ndvi_mean": 0.74,
                    "ndvi_median": 0.75,
                    "ndvi_min": 0.50,
                    "ndvi_max": 0.88,
                    "ndvi_std": 0.06,
                    "cloud_cover_pct": 4.0,
                    "valid_pixel_pct": 96.0,
                }]
                with (
                    patch.object(a.satellite_service, "register_polygon", return_value={"id": "poly_1", "area_ha": 4.2}) as m_reg,
                    patch.object(a.satellite_service, "fetch_ndvi_history", return_value=mock_obs) as m_hist,
                    patch.object(a.satellite_service, "fetch_latest_ndvi_scene_id", return_value="scene_ok_1") as m_scene,
                ):
                    r_ok = self.alice.post(f"/api/farm/{orchard_id}/ndvi/sync", headers=headers)
                    self.assertEqual(r_ok.status_code, 200)
                    body = r_ok.get_json()
                    self.assertEqual(body["status"], "ready")
                    self.assertEqual(body["latest_scene_id"], "scene_ok_1")
                    self.assertEqual(len(body["observations"]), 1)
                    self.assertNotIn(secret, r_ok.text)
                    m_reg.assert_called_once()
                    m_hist.assert_called_once()
                    m_scene.assert_called_once()

                    # Second sync within 12h hits cooldown (zero upstream calls!)
                    r_cool = self.alice.post(f"/api/farm/{orchard_id}/ndvi/sync", headers=headers)
                    self.assertEqual(r_cool.status_code, 200)
                    self.assertTrue(r_cool.get_json()["cooldown_active"])
                    self.assertEqual(m_reg.call_count, 1)
                    self.assertEqual(m_hist.call_count, 1)

                # Dashboard renders real Sentinel-2 provenance & value without exposing secret
                dash = self.alice.get(f"/dashboard?farm_id={orchard_id}")
                self.assertEqual(dash.status_code, 200)
                self.assertIn("Real Sentinel-2", dash.text)
                self.assertIn("2026-12-20", dash.text)
                self.assertIn("0.74", dash.text)
                self.assertNotIn(secret, dash.text)

                # Tile proxy verifies scene ownership, returns nosniff, hides AGRO_API_KEY
                self.assertEqual(self.alice.get(f"/api/farm/{orchard_id}/ndvi-tile/wrong_scene/14/1/1.png").status_code, 404)
                with patch.object(a.satellite_service, "fetch_ndvi_tile_bytes", return_value=(b"\x89PNGok", "image/png")):
                    r_tile = self.alice.get(f"/api/farm/{orchard_id}/ndvi-tile/scene_ok_1/14/1/1.png")
                self.assertEqual(r_tile.status_code, 200)
                self.assertEqual(r_tile.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(r_tile.data, b"\x89PNGok")
                self.assertNotIn(secret.encode(), r_tile.data)
            finally:
                with a.app.app_context():
                    poly = a.SatellitePolygon.query.filter_by(farm_id=orchard_id).first()
                    if poly:
                        a.db.session.delete(poly)
                    orch = a.db.session.get(a.Farm, orchard_id)
                    orch.boundary_coords = None
                    a.db.session.commit()

    def test_sustainability_routes_isolation_and_privacy_benchmark(self):
        a = self.app_module
        orchard_id = self.ids["Orchard"]
        grove_id = self.ids["Grove"]
        meadow_id = self.ids["Meadow"]
        tok = self.csrf_token(self.alice)
        today_dt = datetime.now(timezone.utc).date()
        today = today_dt.isoformat()

        # Anonymous blocked (302 -> /login)
        self.assertEqual(self.anonymous.get(f"/farm/{orchard_id}/sustainability").status_code, 302)
        # Missing CSRF blocked (400)
        self.assertEqual(self.alice.post(f"/farm/{orchard_id}/irrigation", data={"irrigation_date": today, "runtime_minutes": "60", "flow_lpm": "100"}).status_code, 400)
        # Foreign & missing blocked (404)
        self.assertEqual(self.alice.get(f"/farm/{meadow_id}/sustainability").status_code, 404)
        self.assertEqual(self.alice.post(f"/farm/{meadow_id}/irrigation", data={"csrf_token": tok, "irrigation_date": today, "runtime_minutes": "60", "flow_lpm": "100"}).status_code, 404)
        self.assertEqual(self.alice.post(f"/farm/{meadow_id}/harvest", data={"csrf_token": tok, "harvest_date": today, "yield_tonnes": "4.0"}).status_code, 404)

        # Validation rejects future date, negative/zero runtime, NaN
        future = (today_dt + timedelta(days=2)).isoformat()
        self.assertEqual(self.alice.post(f"/farm/{orchard_id}/irrigation", data={"csrf_token": tok, "irrigation_date": future, "runtime_minutes": "60", "flow_lpm": "100"}).status_code, 400)
        self.assertEqual(self.alice.post(f"/farm/{orchard_id}/irrigation", data={"csrf_token": tok, "irrigation_date": today, "runtime_minutes": "0", "flow_lpm": "100"}).status_code, 400)
        self.assertEqual(self.alice.post(f"/farm/{orchard_id}/harvest", data={"csrf_token": tok, "harvest_date": today, "yield_tonnes": "nan"}).status_code, 400)

        try:
            # Valid pump log + harvest for Orchard -> 600 min * 100 L/min = 60 m^3; 0.12 t = 120 kg -> WUE 2.0
            r_irr = self.alice.post(f"/farm/{orchard_id}/irrigation", data={
                "csrf_token": tok, "irrigation_date": today, "runtime_minutes": "600", "flow_lpm": "100", "energy_kwh": "12", "note": "CRI run",
            })
            self.assertEqual(r_irr.status_code, 302)
            r_harv = self.alice.post(f"/farm/{orchard_id}/harvest", data={
                "csrf_token": tok, "harvest_date": today, "yield_tonnes": "0.12", "note": "Trial harvest",
            })
            self.assertEqual(r_harv.status_code, 302)

            # With only 1 farm logged (<3 cohort), peer benchmark stays locked
            page_locked = self.alice.get(f"/farm/{orchard_id}/sustainability")
            self.assertEqual(page_locked.status_code, 200)
            self.assertIn("2.0 kg/m", page_locked.text)
            self.assertIn("Peer Benchmark Locked", page_locked.text)
            self.assertNotIn("Meadow", page_locked.text)

            # Log Grove (Alice) and Meadow (Bob) -> cohort reaches 3 distinct Wheat farms!
            bob_tok = self.csrf_token(self.bob)
            self.assertEqual(self.alice.post(f"/farm/{grove_id}/irrigation", data={"csrf_token": tok, "irrigation_date": today, "runtime_minutes": "1000", "flow_lpm": "100"}).status_code, 302)
            self.assertEqual(self.alice.post(f"/farm/{grove_id}/harvest", data={"csrf_token": tok, "harvest_date": today, "yield_tonnes": "0.10"}).status_code, 302)
            self.assertEqual(self.bob.post(f"/farm/{meadow_id}/irrigation", data={"csrf_token": bob_tok, "irrigation_date": today, "runtime_minutes": "1000", "flow_lpm": "100"}).status_code, 302)
            self.assertEqual(self.bob.post(f"/farm/{meadow_id}/harvest", data={"csrf_token": bob_tok, "harvest_date": today, "yield_tonnes": "0.15"}).status_code, 302)

            page_open = self.alice.get(f"/farm/{orchard_id}/sustainability")
            self.assertEqual(page_open.status_code, 200)
            self.assertIn("3 Wheat farms", page_open.text)
            self.assertIn("100th percentile", page_open.text)
            self.assertIn("1.5 kg/m", page_open.text)
            # Bob's private farm name MUST NEVER appear on Alice's benchmark page!
            self.assertNotIn("Meadow", page_open.text)

            # Cross-farm delete blocked (404); owner delete succeeds
            with a.app.app_context():
                bob_log_id = a.IrrigationLog.query.filter_by(farm_id=meadow_id).first().id
                alice_log_id = a.IrrigationLog.query.filter_by(farm_id=orchard_id).first().id
            self.assertEqual(self.alice.post(f"/farm/{orchard_id}/irrigation/{bob_log_id}/delete", data={"csrf_token": tok}).status_code, 404)
            self.assertEqual(self.alice.post(f"/farm/{orchard_id}/irrigation/{alice_log_id}/delete", data={"csrf_token": tok}).status_code, 302)

            # Dashboard shows link to Sustainability Tracker
            dash = self.alice.get(f"/dashboard?farm_id={orchard_id}")
            self.assertIn(f"/farm/{orchard_id}/sustainability", dash.text)
        finally:
            with a.app.app_context():
                a.IrrigationLog.query.delete()
                a.HarvestRecord.query.delete()
                a.db.session.commit()

    def test_grain_scan_history_and_isolation(self):
        a = self.app_module
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]
        tok = self.csrf_token(self.alice)

        # Foreign farm link rejected (404)
        self.assertEqual(self.alice.post("/grain-check", data={"csrf_token": tok, "farm_id": str(meadow_id), "file": (io.BytesIO(VALID_PNG), "g.png")}).status_code, 404)

        try:
            res = self.alice.post("/grain-check", data={"csrf_token": tok, "farm_id": str(orchard_id), "file": (io.BytesIO(VALID_PNG), "g.png")})
            self.assertEqual(res.status_code, 200)
            self.assertIn("Grade A", res.text)
            self.assertIn("Recent Grain Assessments", res.text)

            with a.app.app_context():
                scan = a.GrainScan.query.order_by(a.GrainScan.id.desc()).first()
                self.assertEqual(scan.grade, "Grade A")
                self.assertEqual(scan.farm_id, orchard_id)
                scan_id = scan.id

            # Bob cannot see or delete Alice's grain scan
            bob_page = self.bob.get("/grain-check")
            self.assertNotIn(f"/grain-check/{scan_id}/delete", bob_page.text)
            bob_tok = self.csrf_token(self.bob)
            self.assertEqual(self.bob.post(f"/grain-check/{scan_id}/delete", data={"csrf_token": bob_tok}).status_code, 404)

            # Owner delete succeeds
            self.assertEqual(self.alice.post(f"/grain-check/{scan_id}/delete", data={"csrf_token": tok}).status_code, 302)
            with a.app.app_context():
                self.assertIsNone(a.db.session.get(a.GrainScan, scan_id))
        finally:
            with a.app.app_context():
                a.GrainScan.query.delete()
                a.db.session.commit()

    def test_marketplace_isolation_and_grain_link(self):
        a = self.app_module
        orchard_id = self.ids["Orchard"]
        meadow_id = self.ids["Meadow"]
        anon = a.app.test_client()

        # Public browse works; auth routes redirect; nav links present
        self.assertEqual(anon.get("/marketplace").status_code, 200)
        self.assertEqual(anon.get("/marketplace/my").status_code, 302)
        self.assertEqual(anon.get("/marketplace/new").status_code, 302)
        self.assertIn('href="/marketplace"', anon.get("/").text)
        self.assertIn('href="/marketplace"', self.alice.get(f"/dashboard?farm_id={orchard_id}").text)

        # Arbitrary notice query text must not reflect
        spoof = anon.get("/marketplace?notice=Fake+Urgent+Payment")
        self.assertNotIn("Fake Urgent Payment", spoof.text)

        tok_a = self.csrf_token(self.alice)
        tok_b = self.csrf_token(self.bob)

        try:
            with a.app.app_context():
                alice_gs = a.GrainScan(
                    user_id=a.User.query.filter_by(username="alice").first().id,
                    farm_id=orchard_id,
                    image_filename="a" * 32 + ".jpg",
                    healthy_count=19, bad_count=1, impurity_count=0,
                    total_count=20, healthy_pct=95.0, grade="Grade A",
                )
                bob_gs = a.GrainScan(
                    user_id=a.User.query.filter_by(username="bob").first().id,
                    farm_id=meadow_id,
                    image_filename="b" * 32 + ".jpg",
                    healthy_count=10, bad_count=10, impurity_count=0,
                    total_count=20, healthy_pct=50.0, grade="Grade C",
                )
                a.db.session.add_all([alice_gs, bob_gs])
                a.db.session.commit()
                alice_gs_id = alice_gs.id
                bob_gs_id = bob_gs.id

            base_form = {
                "csrf_token": tok_a,
                "listing_type": "sell_harvest",
                "category": "Wheat",
                "title": "Alice Sharbati Harvest",
                "description": "Clean dry rabi wheat",
                "price_inr": "2400",
                "unit": "quintal",
                "quantity": "15",
                "location": "Ludhiana, Punjab",
            }
            # Missing CSRF rejected (400)
            no_csrf = dict(base_form)
            no_csrf.pop("csrf_token")
            self.assertEqual(self.alice.post("/marketplace/new", data=no_csrf).status_code, 400)

            # Foreign farm_id and foreign grain_scan_id rejected (404)
            self.assertEqual(self.alice.post("/marketplace/new", data={**base_form, "farm_id": str(meadow_id)}).status_code, 404)
            self.assertEqual(self.alice.post("/marketplace/new", data={**base_form, "grain_scan_id": str(bob_gs_id)}).status_code, 404)

            # Valid listing with Alice's farm & Grade A grain scan
            r_create = self.alice.post("/marketplace/new", data={
                **base_form,
                "farm_id": str(orchard_id),
                "grain_scan_id": str(alice_gs_id),
            })
            self.assertEqual(r_create.status_code, 302)
            with a.app.app_context():
                listing = a.MarketListing.query.order_by(a.MarketListing.id.desc()).first()
                listing_id = listing.id

            # Public page shows title, Grade A badge, and filters correctly
            pub = anon.get("/marketplace?type=sell_harvest&category=Wheat")
            self.assertEqual(pub.status_code, 200)
            self.assertIn("Alice Sharbati Harvest", pub.text)
            self.assertIn("Grade A", pub.text)
            self.assertIn("95.0% Healthy", pub.text)

            # Self-inquiry rejected (400)
            self.assertEqual(self.alice.post(f"/marketplace/{listing_id}/inquire", data={
                "csrf_token": tok_a, "message": "Self test inquiry", "contact_info": "9999988888",
            }).status_code, 400)

            # Bob submits private inquiry
            secret_phone = "9876500011"
            r_inq = self.bob.post(f"/marketplace/{listing_id}/inquire", data={
                "csrf_token": tok_b, "message": "Need 10 quintals soon", "contact_info": secret_phone,
            })
            self.assertEqual(r_inq.status_code, 302)
            self.assertIn("notice=inquiry_sent", r_inq.headers["Location"])
            self.assertIn("Your inquiry was sent privately", anon.get("/marketplace?notice=inquiry_sent").text)

            # Public browse MUST NEVER leak Bob's contact info or inquiry message
            pub_after = anon.get("/marketplace")
            self.assertNotIn(secret_phone, pub_after.text)
            self.assertNotIn("Need 10 quintals soon", pub_after.text)

            # Alice sees incoming private inquiry; Bob sees it under sent inquiries
            alice_my = self.alice.get("/marketplace/my")
            self.assertIn("Need 10 quintals soon", alice_my.text)
            self.assertIn(secret_phone, alice_my.text)
            bob_my = self.bob.get("/marketplace/my")
            self.assertIn("Alice Sharbati Harvest", bob_my.text)
            self.assertIn("Need 10 quintals soon", bob_my.text)

            # Bob cannot close or delete Alice's listing (404)
            self.assertEqual(self.bob.post(f"/marketplace/{listing_id}/toggle-status", data={"csrf_token": tok_b}).status_code, 404)
            self.assertEqual(self.bob.post(f"/marketplace/{listing_id}/delete", data={"csrf_token": tok_b}).status_code, 404)

            # Owner close hides listing from public browse
            self.assertEqual(self.alice.post(f"/marketplace/{listing_id}/toggle-status", data={"csrf_token": tok_a}).status_code, 302)
            self.assertNotIn("Alice Sharbati Harvest", anon.get("/marketplace").text)

            # Owner delete removes listing and cascades inquiries
            self.assertEqual(self.alice.post(f"/marketplace/{listing_id}/delete", data={"csrf_token": tok_a}).status_code, 302)
            with a.app.app_context():
                self.assertIsNone(a.db.session.get(a.MarketListing, listing_id))
                self.assertEqual(a.MarketInquiry.query.filter_by(listing_id=listing_id).count(), 0)
        finally:
            with a.app.app_context():
                a.MarketInquiry.query.delete()
                a.MarketListing.query.delete()
                a.GrainScan.query.delete()
                a.db.session.commit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
