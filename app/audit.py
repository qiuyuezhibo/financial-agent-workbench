"""Append-only evidence records and atomic local cache files."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import uuid4

from .settings import canonical_json

FILE_LOCK = RLock()


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, canonical_json(value).encode("utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Audit:
    def __init__(self, home):
        self.path = home / "logs" / "audit.jsonl"

    def write(self, event, details, event_id=None):
        row = {"event": event, "id": event_id or uuid4().hex, "recorded_at": timestamp(), **details}
        with FILE_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(canonical_json(row) + "\n")
        return row

    def get(self, event_id):
        with FILE_LOCK:
            if not self.path.exists():
                return None
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event["id"] == event_id:
                        return event
        return None
