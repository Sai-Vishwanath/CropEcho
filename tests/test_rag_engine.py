"""Offline unit tests for rag_engine (no network, no real chroma_db)."""
import contextlib
import importlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _SystemMessage(_FakeMessage):
    pass


class _HumanMessage(_FakeMessage):
    pass


def _make_doc(text, source="wheat_guide.pdf", page=0):
    return SimpleNamespace(page_content=text, metadata={"source": source, "page": page})


class RagEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cropecho-rag-test-")
        self.addCleanup(self.tmp.cleanup)
        self.db_dir = Path(self.tmp.name) / "chroma_store"

        self.embeddings_cls = Mock(return_value="fake-embeddings")
        self.chroma_store = Mock()
        self.chroma_store.similarity_search_with_relevance_scores.return_value = [
            (_make_doc("Apply balanced fungicide for brown rust.", "wheat.pdf", 2), 0.82),
        ]
        self.chroma_cls = Mock(return_value=self.chroma_store)
        self.llm_instance = Mock()
        self.llm_instance.invoke.return_value = SimpleNamespace(content="Spray recommended fungicide safely.")
        self.chat_groq_cls = Mock(return_value=self.llm_instance)

        fake_modules = {
            "langchain_community.embeddings": ModuleType("langchain_community.embeddings"),
            "langchain_community.vectorstores": ModuleType("langchain_community.vectorstores"),
            "langchain_groq": ModuleType("langchain_groq"),
            "langchain_core.messages": ModuleType("langchain_core.messages"),
        }
        fake_modules["langchain_community.embeddings"].SentenceTransformerEmbeddings = self.embeddings_cls
        fake_modules["langchain_community.vectorstores"].Chroma = self.chroma_cls
        fake_modules["langchain_groq"].ChatGroq = self.chat_groq_cls
        fake_modules["langchain_core.messages"].SystemMessage = _SystemMessage
        fake_modules["langchain_core.messages"].HumanMessage = _HumanMessage

        self.enterContext(patch.dict(sys.modules, fake_modules))
        self.enterContext(patch.dict(os.environ, {"GROQ_API_KEY": "test-groq-key"}, clear=False))
        os.environ.pop("GROQ_MODEL", None)
        os.environ.pop("RAG_MIN_SCORE", None)

        import rag_engine

        self.rag = importlib.reload(rag_engine)
        self.rag.DB_DIR = str(self.db_dir)
        self.rag._vector_store = None
        self.rag._vector_store_dir = None
        self.rag._llm_cache.clear()

    def test_lazy_import_does_not_initialize_store_or_llm(self):
        self.embeddings_cls.assert_not_called()
        self.chroma_cls.assert_not_called()
        self.chat_groq_cls.assert_not_called()

    def test_missing_store_returns_no_store_and_is_not_latched(self):
        # First call: directory does not exist -> no_store
        res1 = self.rag.get_rag_advice("Plot A", "Wheat", 45.0, 0.7, disease="brown_rust")
        self.assertEqual(res1["status"], "no_store")
        self.assertFalse(res1["validated"])
        self.assertIsNone(self.rag._vector_store)
        self.chroma_cls.assert_not_called()

        # Store appears with .ready marker -> second call opens it cleanly
        self.db_dir.mkdir()
        (self.db_dir / ".ready").write_text("ok", encoding="utf-8")
        res2 = self.rag.get_rag_advice("Plot A", "Wheat", 45.0, 0.7, disease="brown_rust")
        self.assertEqual(res2["status"], "success")
        self.chroma_cls.assert_called_once()
        self.assertEqual(res2["sources"], ["wheat.pdf (p. 3)"])

    def test_legacy_chroma_sqlite3_marker_supported(self):
        self.db_dir.mkdir()
        (self.db_dir / "chroma.sqlite3").write_bytes(b"sqlite")
        res = self.rag.get_rag_advice("Legacy Plot", "Wheat", 50.0, 0.65)
        self.assertEqual(res["status"], "success")
        self.chroma_cls.assert_called_once()

    def test_store_init_error_returns_no_store_not_provider_error(self):
        self.db_dir.mkdir()
        (self.db_dir / ".ready").write_text("ok", encoding="utf-8")
        self.chroma_cls.side_effect = RuntimeError("secret-db-path-failure")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            res = self.rag.get_rag_advice("Plot A", "Wheat", 45.0, 0.7)
        self.assertEqual(res["status"], "no_store")
        self.assertIsNone(res["model"])
        self.assertIn("RuntimeError", stdout.getvalue())
        self.assertNotIn("secret-db-path-failure", stdout.getvalue())
        self.chat_groq_cls.assert_not_called()

    def test_relevance_threshold_filtering_and_empty_evidence(self):
        self.db_dir.mkdir()
        (self.db_dir / ".ready").write_text("ok", encoding="utf-8")
        self.chroma_store.similarity_search_with_relevance_scores.return_value = [
            (_make_doc("Low score doc", "low.pdf", 0), 0.35),
            (_make_doc("Bool score doc", "bool.pdf", 0), True),
            (_make_doc("NaN score doc", "nan.pdf", 0), float("nan")),
        ]
        with patch.dict(os.environ, {"RAG_MIN_SCORE": "0.5"}, clear=False):
            res = self.rag.get_rag_advice("Plot A", "Wheat", 45.0, 0.7)
        self.assertEqual(res["status"], "empty_evidence")
        self.assertEqual(res["sources"], [])
        self.chat_groq_cls.assert_not_called()

    def test_none_telemetry_omitted_and_messages_typed(self):
        self.db_dir.mkdir()
        (self.db_dir / ".ready").write_text("ok", encoding="utf-8")
        res = self.rag.get_rag_advice("Plot A", "Wheat", None, None, disease="brown_rust")
        self.assertEqual(res["status"], "success")
        query = self.chroma_store.similarity_search_with_relevance_scores.call_args.args[0]
        self.assertNotIn("None", query)
        self.assertNotIn("moisture", query.lower())
        self.assertNotIn("ndvi", query.lower())
        self.assertIn("brown_rust", query)

        messages = self.llm_instance.invoke.call_args.args[0]
        self.assertEqual(len(messages), 2)
        self.assertIsInstance(messages[0], _SystemMessage)
        self.assertIsInstance(messages[1], _HumanMessage)
        self.assertNotIn("None", messages[1].content)
        self.assertNotIn("Soil Moisture", messages[1].content)
        self.assertNotIn("Satellite NDVI", messages[1].content)

    def test_empty_llm_content_returns_provider_error(self):
        self.db_dir.mkdir()
        (self.db_dir / ".ready").write_text("ok", encoding="utf-8")
        for bad_content in ("", "   \n\t  ", None):
            with self.subTest(content=bad_content):
                self.llm_instance.invoke.return_value = SimpleNamespace(content=bad_content)
                with contextlib.redirect_stdout(io.StringIO()):
                    res = self.rag.get_rag_advice("Plot A", "Wheat", 45.0, 0.7)
                self.assertEqual(res["status"], "provider_error")
                self.assertEqual(res["sources"], ["wheat.pdf (p. 3)"])

    def test_groq_model_default_override_and_shared_helper_timeout(self):
        # Default model when GROQ_MODEL is unset or blank
        with patch.dict(os.environ, {"GROQ_MODEL": "   "}, clear=False):
            out = self.rag.generate_groq_text("hello", system_prompt="sys")
        self.assertEqual(out, "Spray recommended fungicide safely.")
        self.chat_groq_cls.assert_called_once_with(
            model_name="llama-3.3-70b-versatile",
            api_key="test-groq-key",
            timeout=30,
        )

        # Custom GROQ_MODEL override creates a separate cached client with timeout=30
        with patch.dict(os.environ, {"GROQ_MODEL": "custom-model-9b"}, clear=False):
            self.rag.generate_groq_text("hi")
            self.rag.generate_groq_text("hi again")
        self.assertEqual(self.chat_groq_cls.call_count, 2)
        self.assertEqual(
            self.chat_groq_cls.call_args.kwargs,
            {"model_name": "custom-model-9b", "api_key": "test-groq-key", "timeout": 30},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
