"""Durable, immutable attempt starts: a killed process cannot erase its count."""
import json
import os
from pathlib import Path
import time
import uuid


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Journal:
    def __init__(self, folder, context=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.context = context or {}
        self.counts = {}
        for path in self.folder.glob("*.start.json"):
            kind = json.loads(path.read_text())["kind"]
            self.counts[kind] = self.counts.get(kind, 0)+1

    def begin(self, kind, details):
        token = uuid.uuid4().hex
        entry = {"id": token, "kind": kind, "context": self.context, "details": details,
                 "pid": os.getpid(), "started_unix_seconds": time.time()}
        durable_json(self.folder/(token+".start.json"), entry)
        self.counts[kind] = self.counts.get(kind, 0)+1
        return token

    def finish(self, token, outcome):
        durable_json(self.folder/(token+".end.json"), {"id": token, **outcome})

    def records(self):
        result = []
        for path in sorted(self.folder.glob("*.start.json")):
            start = json.loads(path.read_text())
            end = self.folder/(start["id"]+".end.json")
            result.append({**start, "outcome": json.loads(end.read_text()) if end.exists() else {"status": "unfinished"}})
        return result

    def unfinished(self):
        return [r for r in self.records() if r["outcome"]["status"] == "unfinished"]
