"""Offline characterization of CropEcho's September fusion route. Run with a local Git repo."""
import argparse
import base64
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

COMMIT = "8e747fb90617b12115e7e2a05c6765234475dc99"
MODEL = "llama-3.3-70b-versatile"
FALLBACK = "The RAG Engine is currently recalibrating."
NO_STORE = "Knowledge base is empty. Please add PDFs to the 'knowledge_base' folder and restart the server."
EXPECTED_ADVICE = {
    "success": "STUB_ADVICE",
    "404": FALLBACK,
    "400": FALLBACK,
    "empty": "STUB_EMPTY_CONTEXT",
    "vision": "STUB_ADVICE",
    "no_store": NO_STORE,
}
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGPgSmYGAADrAHG/xnYCAAAAAElFTkSuQmCC"
)


def stub_module(name, **members):
    module = ModuleType(name)
    vars(module).update(members)
    sys.modules[name] = module


def characterize(repo, root, case, git_exe="git"):
    # Export only the blobs used by this path. No checkout, LFS, or working-tree reads.
    for name in ("app.py", "rag_engine.py", "templates/index.html"):
        blob = subprocess.check_output([git_exe, "-C", repo, "cat-file", "blob", f"{COMMIT}:{name}"])
        destination = root / name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(blob)

    uploads = root / "static" / "uploads"
    database = root / "instance" / "cropecho.db"
    denied = []

    def guard(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo") or (
            event == "sqlite3.connect" and Path(args[0]).resolve() != database
        ):
            denied.append(event)
            raise RuntimeError(f"Isolation guard blocked {event}")

    sys.addaudithook(guard)
    sys.path.insert(0, str(root))
    (root / "chroma_db").mkdir()
    (root / "chroma_db" / "fixture").touch()
    vision = Mock(return_value=("brown_rust", 98))
    if case == "vision":
        vision.side_effect = RuntimeError("synthetic vision failure")
    passages = [] if case == "empty" else [SimpleNamespace(page_content="synthetic wheat passage")]
    search = Mock(return_value=passages)
    invoke = Mock(return_value=SimpleNamespace(content=(
        "STUB_EMPTY_CONTEXT" if case == "empty" else "STUB_ADVICE"
    )))
    if case in ("404", "400"):
        invoke.side_effect = HTTPError("synthetic", int(case), "simulated", {}, None)
    provider = Mock(return_value=SimpleNamespace(invoke=invoke))
    stub_module("dotenv", load_dotenv=lambda: None)
    stub_module("groq", Groq=Mock())
    stub_module("core.sensor_engine", CropEchoEngine=Mock())
    stub_module("inference.predict_grain", predict_wheat_quality=Mock())
    stub_module("inference.predict_disease", predict_wheat_disease=vision)
    stub_module("langchain_community.document_loaders", PyPDFDirectoryLoader=Mock())
    stub_module("langchain_text_splitters", CharacterTextSplitter=Mock())
    stub_module("langchain_community.embeddings", SentenceTransformerEmbeddings=Mock())
    stub_module("langchain_community.vectorstores", Chroma=Mock(return_value=SimpleNamespace(similarity_search=search)))
    stub_module("langchain_groq", ChatGroq=provider)

    import app as a
    import rag_engine

    assert Path(a.__file__).resolve() == root / "app.py"
    assert Path(rag_engine.__file__).resolve() == root / "rag_engine.py"
    assert Path(a.app.instance_path).resolve() == database.parent
    assert Path(a.app.config["UPLOAD_FOLDER"]).resolve() == uploads
    if case == "no_store":
        rag_engine.vector_store = None

    names = ("Fixture Orchard", "Fixture Meadow")
    ids = []
    with a.app.app_context():
        active_db = a.db.session.execute(a.db.text("PRAGMA database_list")).all()
        assert [(name, Path(path).resolve()) for _, name, path in active_db if (name, path) != ("temp", "")] == [("main", database)]
        for index, name in enumerate(names):
            user = a.User(username=f"owner{index}", password_hash=a.generate_password_hash("test-only"))
            farm = a.Farm(name=name, owner=user, center_lat=1, center_lon=2, crop_type="Wheat")
            a.db.session.add(farm)
            a.db.session.flush()
            a.db.session.add(a.FieldRecord(farm_id=farm.id, moisture=50 + index, ndvi=.65))
            ids.append((user.id, farm.id))
        a.db.session.commit()

    clients = [a.app.test_client() for _ in names]
    anonymous = a.app.test_client()
    for index, client in enumerate(clients):
        response = client.post("/login", data={"username": f"owner{index}", "password": "test-only"})
        assert response.status_code == 302 and response.location.endswith("/dashboard")
    for index, client in enumerate(clients):
        with client.session_transaction() as session:
            assert session["_user_id"] == str(ids[index][0])
        page = client.get("/")
        assert page.status_code == 200
        assert names[index] in page.text and names[1-index] not in page.text
    page = anonymous.get("/")
    assert page.status_code == 200 and all(name not in page.text for name in names)
    with anonymous.session_transaction() as session:
        assert "_user_id" not in session

    with a.app.app_context():
        assert a.ScanHistory.query.count() == 0 and a.FieldRecord.query.count() == 2
    target = ids[0][1]
    response = anonymous.post(f"/api/farm/{target}/fusion-scan",
                              data={"file": (io.BytesIO(PNG), "fixture.png")})
    raw_label = "Unknown (Vision Model Error)" if case == "vision" else "brown_rust"
    advice = EXPECTED_ADVICE[case]
    assert response.status_code == 200, response.status_code
    assert response.json == {"disease": raw_label.replace("_", " ").title(), "advice": advice}, response.json
    vision.assert_called_once()
    saved_file = Path(vision.call_args.args[0]).resolve()
    assert saved_file == uploads / "fixture.png" and saved_file.read_bytes() == PNG
    if case == "no_store":
        search.assert_not_called()
        provider.assert_not_called()
        invoke.assert_not_called()
    else:
        search.assert_called_once()
        provider.assert_called_once_with(model_name=MODEL, api_key="test-only")
        invoke.assert_called_once()
        prompt = invoke.call_args.args[0]
        assert ("synthetic wheat passage" in prompt) == bool(passages)
    with a.app.app_context():
        scan = a.ScanHistory.query.one()
        assert (scan.farm_id, scan.disease, scan.advice) == (target, raw_label, advice)
        assert a.FieldRecord.query.count() == 3
        for index, (owner_id, farm_id) in enumerate(ids):
            farm = a.db.session.get(a.Farm, farm_id)
            assert farm.user_id == owner_id
            rows = a.FieldRecord.query.filter_by(farm_id=farm_id).order_by(a.FieldRecord.id).all()
            assert len(rows) == (2 if index == 0 else 1)
            assert all((r.moisture, r.ndvi) == (50 + index, .65) for r in rows)
            assert rows[0].advice is None
        assert a.FieldRecord.query.order_by(a.FieldRecord.id.desc()).first().advice == f"DISEASE DETECTED: {raw_label}. {advice}"
    assert not denied, denied
    print(f"PASS {case}: HTTP 200, invocations={invoke.call_count}, scans +1, telemetry +1, destinations verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="local Git repository containing the pinned commit")
    args = parser.parse_args()
    repo = args.repo.resolve()
    git_exe = shutil.which("git")
    if not git_exe:
        raise SystemExit("git executable not found on PATH")
    script = Path(__file__).resolve()
    failures = []
    for case in EXPECTED_ADVICE:
        with tempfile.TemporaryDirectory(prefix="cropecho-characterization-") as tmp:
            env = {"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "TEMP": tmp, "TMP": tmp,
                   "SECRET_KEY": "fixture-session-key", "GROQ_API_KEY": "test-only"}
            for key in ("SYSTEMROOT", "WINDIR"):
                if key in os.environ:
                    env[key] = os.environ[key]
            # Only the launcher creates roots. Worker imports this file without executing main.
            worker = ("import runpy,sys; from pathlib import Path; "
                      "runpy.run_path(sys.argv[1])['characterize'](sys.argv[2], Path.cwd(), sys.argv[3], sys.argv[4])")
            result = subprocess.run([sys.executable, "-IB", "-X", "utf8", "-c", worker, script, repo, case, git_exe],
                                    cwd=tmp, env=env)
            if result.returncode:
                failures.append(case)
    if failures:
        raise SystemExit(f"Characterization mismatch or harness error: {', '.join(failures)}")
    print(f"{len(EXPECTED_ADVICE)} September characterization scenarios passed")


if __name__ == "__main__":
    main()
