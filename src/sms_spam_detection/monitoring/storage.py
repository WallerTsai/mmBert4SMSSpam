import json
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import asdict, astuple, fields
from math import isnan
from pathlib import Path
from time import perf_counter_ns, time_ns

from .config import MonitorConfig
from .events import CudaPeak, Event, ModelSample, Observation, Snapshot, Step
from .hardware import Hardware

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, started_utc_ns INTEGER, origin_ns INTEGER,
    trainer_pid INTEGER, config TEXT, finished_ns INTEGER
);
CREATE TABLE IF NOT EXISTS cuda_peaks (
    session_id TEXT, received_ns INTEGER, event_time_ns INTEGER,
    global_step INTEGER, event TEXT, max_memory_allocated_bytes INTEGER,
    max_memory_reserved_bytes INTEGER
);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT, received_ns INTEGER, event_time_ns INTEGER,
    global_step INTEGER, epoch REAL, name TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    session_id TEXT, received_ns INTEGER, event_time_ns INTEGER,
    global_step INTEGER, epoch REAL, begin_ns INTEGER, loss REAL,
    learning_rate REAL, grad_norm REAL, batch_size INTEGER, valid_tokens INTEGER,
    padding_tokens INTEGER, allocated_bytes INTEGER, reserved_bytes INTEGER,
    update_skipped INTEGER, PRIMARY KEY (session_id, global_step)
);
CREATE TABLE IF NOT EXISTS model_metrics (
    session_id TEXT, received_ns INTEGER, event_time_ns INTEGER,
    global_step INTEGER, phase TEXT, metric TEXT, value REAL
);
CREATE INDEX IF NOT EXISTS model_step ON model_metrics(session_id, global_step);
"""


def _scalar(value: float) -> float | str:
    # SQLite would silently convert a floating-point NaN to NULL (unavailable).
    return "NaN" if isnan(value) else value


class Recorder:
    def __init__(self, db: sqlite3.Connection, session_id: str):
        self.db = db
        self.session_id = session_id

    def append(self, record: Observation, received_ns: int) -> None:
        prefix = (self.session_id, received_ns)
        if isinstance(record, ModelSample):
            self.db.executemany(
                "INSERT INTO model_metrics VALUES (?,?,?,?,?,?,?)",
                (
                    (
                        *prefix,
                        record.event_time_ns,
                        record.global_step,
                        record.phase,
                        key,
                        _scalar(value),
                    )
                    for key, value in record.metrics.items()
                ),
            )
            return
        if isinstance(record, Snapshot):
            table = "hardware"
            values = (
                *prefix,
                record.sample_begin_ns,
                record.sample_end_ns,
                *astuple(record.hardware),
            )
        elif isinstance(record, Step):
            table = "steps"
            values = (
                *prefix,
                *(_scalar(v) if isinstance(v, float) else v for v in astuple(record)),
            )
        elif isinstance(record, CudaPeak):
            table = "cuda_peaks"
            values = (*prefix, *astuple(record))
        elif isinstance(record, Event):
            table = "events"
            values = (*prefix, *astuple(record))
        else:
            raise TypeError(type(record))
        placeholders = ",".join("?" for _ in values)
        self.db.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)


@contextmanager
def recording(
    path: Path, session_id: str, pid: int, config: MonitorConfig
) -> Generator[Recorder]:
    """Store absolute monotonic nanoseconds. Subtract origin_ns for the session timeline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(_SCHEMA)
        columns = ", ".join(f'"{field.name}"' for field in fields(Hardware))
        db.execute(f"""CREATE TABLE IF NOT EXISTS hardware (
            session_id TEXT, received_ns INTEGER, sample_begin_ns INTEGER,
            sample_end_ns INTEGER, {columns}, PRIMARY KEY (session_id, sample_begin_ns))""")
        db.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, NULL)",
            (session_id, time_ns(), perf_counter_ns(), pid, json.dumps(asdict(config))),
        )
        db.commit()
        try:
            yield Recorder(db, session_id)
        except BaseException:
            db.commit()
            raise
        db.execute(
            "UPDATE sessions SET finished_ns=? WHERE session_id=?",
            (perf_counter_ns(), session_id),
        )
        db.commit()
