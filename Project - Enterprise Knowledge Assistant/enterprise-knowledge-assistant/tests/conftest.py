"""Test configuration. Runs before any test module imports `app`, so the
cached Settings pick these values up. No Postgres, no Chroma server, no LLM
and no network are needed: external calls are faked per test.
"""

import os
import tempfile

os.environ.setdefault("CHROMA_PERSIST_DIR", tempfile.mkdtemp(prefix="eka-test-chroma-"))
os.environ.setdefault("DATABASE_URL", "postgresql://nobody:nothing@127.0.0.1:1/none")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-for-hs256")
os.environ.setdefault("DEMO_USERNAME", "demo")
os.environ.setdefault("DEMO_PASSWORD", "demo-password")
os.environ.setdefault("MAX_RETRIEVAL_ATTEMPTS", "3")
