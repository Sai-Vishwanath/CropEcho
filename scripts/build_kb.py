"""Standalone offline CLI to build the local ChromaDB knowledge base atomically.

This script is intentionally separate from the Flask app and must NEVER be
imported by app.py or rag_engine.py.
"""

import argparse
import os
import shutil
import sys
import tempfile
import uuid

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE_DIR = os.path.join(REPO_ROOT, "knowledge_base")
DEFAULT_TARGET_DIR = os.path.join(REPO_ROOT, "chroma_db")
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 200
READY_MARKER = ".ready"


def _swap_directory_atomic(staging_dir, target_dir):
    """Replace target_dir with staging_dir using a sibling backup and rollback."""
    parent_dir = os.path.dirname(target_dir)
    target_name = os.path.basename(target_dir)
    backup_dir = None

    if os.path.exists(target_dir):
        backup_dir = os.path.join(parent_dir, f".{target_name}.backup-{uuid.uuid4().hex}")
        os.replace(target_dir, backup_dir)

    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if backup_dir is not None and os.path.exists(backup_dir) and not os.path.exists(target_dir):
            try:
                os.replace(backup_dir, target_dir)
            except Exception as rollback_err:
                print(
                    f"Rollback failed ({type(rollback_err).__name__}); backup retained at {backup_dir}",
                    file=sys.stderr,
                )
        raise

    if backup_dir is not None and os.path.exists(backup_dir):
        shutil.rmtree(backup_dir, ignore_errors=True)


def build_kb(
    source_dir=DEFAULT_SOURCE_DIR,
    target_dir=None,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    embedding_model=DEFAULT_EMBEDDING_MODEL,
):
    """Load PDFs, chunk and embed them into a staging dir, mark .ready, and swap."""
    if target_dir is None:
        target_dir = os.getenv("CHROMA_DB_DIR", "").strip() or DEFAULT_TARGET_DIR

    source_dir = os.path.abspath(source_dir)
    target_dir = os.path.abspath(target_dir)

    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    parent_dir = os.path.dirname(target_dir)
    target_name = os.path.basename(target_dir) or "chroma_db"
    os.makedirs(parent_dir, exist_ok=True)

    staging_dir = tempfile.mkdtemp(prefix=f".{target_name}.staging-", dir=parent_dir)
    swapped = False
    try:
        from langchain_community.document_loaders import PyPDFDirectoryLoader
        from langchain_community.embeddings import SentenceTransformerEmbeddings
        from langchain_community.vectorstores import Chroma
        from langchain_text_splitters import CharacterTextSplitter

        loader = PyPDFDirectoryLoader(source_dir)
        documents = loader.load()
        if not documents:
            raise RuntimeError(f"No PDF documents loaded from {source_dir}")

        splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise RuntimeError("Text splitter produced zero chunks")

        embeddings = SentenceTransformerEmbeddings(model_name=embedding_model)
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=staging_dir,
        )
        persist_fn = getattr(store, "persist", None)
        if callable(persist_fn):
            persist_fn()

        # Write the readiness marker LAST before swapping into place.
        ready_path = os.path.join(staging_dir, READY_MARKER)
        with open(ready_path, "w", encoding="utf-8") as marker:
            marker.write(f"chunks={len(chunks)}\nmodel={embedding_model}\n")

        _swap_directory_atomic(staging_dir, target_dir)
        swapped = True
        return len(chunks)
    finally:
        if not swapped and os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the local CropEcho ChromaDB knowledge base offline."
    )
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE_DIR,
        help="Directory containing source PDF files (default: knowledge_base/).",
    )
    parser.add_argument(
        "--target",
        default=os.getenv("CHROMA_DB_DIR", "").strip() or DEFAULT_TARGET_DIR,
        help="Target ChromaDB directory (default: CHROMA_DB_DIR or chroma_db/).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="CharacterTextSplitter chunk size (default: 800).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="CharacterTextSplitter chunk overlap (default: 200).",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="SentenceTransformer model name (default: all-MiniLM-L6-v2).",
    )
    args = parser.parse_args(argv)

    chunk_count = build_kb(
        source_dir=args.source,
        target_dir=args.target,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
    )
    print(f"Built knowledge base at {os.path.abspath(args.target)} ({chunk_count} chunks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
