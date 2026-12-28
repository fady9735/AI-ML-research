"""SQLite-backed job queue. Exactly one worker is intended per deployment."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
import uuid


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    inputs_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    progress REAL NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT 'Queued',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    created_epoch REAL NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, created_epoch);
            ''')

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA busy_timeout=10000')
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _job(row):
        if row is None:
            return None
        item = dict(row)
        item['inputs'] = json.loads(item.pop('inputs_json'))
        item['result'] = json.loads(item.pop('result_json')) if item['result_json'] else None
        item['cancel_requested'] = bool(item['cancel_requested'])
        item.pop('created_epoch')
        return item

    def submit(self, kind, inputs, max_active=10, max_hour=30):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            active = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            recent = db.execute('SELECT COUNT(*) FROM jobs WHERE created_epoch>=?', (time.time()-3600,)).fetchone()[0]
            if active >= max_active or recent >= max_hour:
                raise ValueError('The job limit has been reached. Try again after existing jobs finish.')
            identity = uuid.uuid4().hex
            now = timestamp()
            db.execute('INSERT INTO jobs (id,kind,status,inputs_json,created_at,updated_at,created_epoch) VALUES (?,?,?,?,?,?,?)',
                       (identity, kind, 'queued', json.dumps(inputs), now, now, time.time()))
            return self._job(db.execute('SELECT * FROM jobs WHERE id=?', (identity,)).fetchone())

    def get(self, identity):
        with self.connection() as db:
            return self._job(db.execute('SELECT * FROM jobs WHERE id=?', (identity,)).fetchone())

    def list(self, limit=30):
        with self.connection() as db:
            return [self._job(row) for row in db.execute('SELECT * FROM jobs ORDER BY created_epoch DESC LIMIT ?', (limit,))]

    def claim(self):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_epoch LIMIT 1").fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='running',message='Starting',updated_at=? WHERE id=?", (timestamp(), row['id']))
            return self._job(db.execute('SELECT * FROM jobs WHERE id=?', (row['id'],)).fetchone())

    def update(self, identity, *, progress=None, message=None, status=None, result=None, error=None):
        values, fields = [], []
        for name, value in [('progress', progress), ('message', message), ('status', status),
                            ('error', error)]:
            if value is not None:
                fields.append(f'{name}=?')
                values.append(value)
        if result is not None:
            fields.append('result_json=?')
            values.append(json.dumps(result, allow_nan=False))
        fields.append('updated_at=?')
        values.append(timestamp())
        values.append(identity)
        with self.connection() as db:
            db.execute(f"UPDATE jobs SET {','.join(fields)} WHERE id=?", values)

    def cancel(self, identity):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status FROM jobs WHERE id=?', (identity,)).fetchone()
            if row is None:
                return False
            if row['status'] == 'queued':
                db.execute("UPDATE jobs SET status='cancelled',message='Cancelled',updated_at=? WHERE id=?",
                           (timestamp(), identity))
            elif row['status'] == 'running':
                db.execute('UPDATE jobs SET cancel_requested=1,message=?,updated_at=? WHERE id=?',
                           ('Cancelling after the current step', timestamp(), identity))
            return True

    def interrupted_jobs(self):
        with self.connection() as db:
            db.execute("UPDATE jobs SET status='failed',error='Worker restarted during this job',message='Interrupted',updated_at=? WHERE status='running'",
                       (timestamp(),))
