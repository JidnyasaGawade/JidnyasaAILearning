"""Uploads every file in seed/documents/ through the API — the same
POST /api/v1/documents path the UI uses. Safe to re-run: identical files are
recognised by content hash and skipped.

    docker compose exec api python scripts/seed_documents.py
    python scripts/seed_documents.py --api http://localhost:8000      # from the host
    python scripts/seed_documents.py --dir seed/adversarial           # the injection demo file
"""

import argparse
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=os.environ.get("EVAL_API_URL", "http://localhost:8000"))
    parser.add_argument("--dir", default=str(ROOT / "seed" / "documents"))
    parser.add_argument("--username", default=os.environ.get("DEMO_USERNAME", "demo"))
    parser.add_argument("--password", default=os.environ.get("DEMO_PASSWORD", "demo-password"))
    args = parser.parse_args()

    login = requests.post(
        f"{args.api}/api/v1/auth/token",
        data={"username": args.username, "password": args.password},
        timeout=10,
    )
    if not login.ok:
        print(f"Login failed ({login.status_code}): {login.text}")
        return 1
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    files = sorted(
        p for p in Path(args.dir).iterdir() if p.suffix.lower() in SUPPORTED and p.stem.lower() != "readme"
    )
    failures = 0
    for path in files:
        r = requests.post(
            f"{args.api}/api/v1/documents",
            files={"file": (path.name, path.read_bytes())},
            headers=headers,
            timeout=(5, 300),
        )
        if r.ok:
            body = r.json()
            print(f"  {body['status']:<9} {path.name:<45} {body['document']['chunk_count']:>3} chunks")
        else:
            failures += 1
            print(f"  FAILED    {path.name}: {r.status_code} {r.text[:300]}")
    print(f"Done: {len(files) - failures}/{len(files)} documents.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
