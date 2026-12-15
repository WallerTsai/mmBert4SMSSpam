from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns, time_ns
from typing import Any

from sqlalchemy import URL, Connection, create_engine, insert, update
from sqlalchemy.pool import NullPool

from .config import MonitorConfig
from .events import CudaPeak, ModelSample, Observation, Snapshot, Step
from .schema import (
    Base,
    CudaPeakRecord,
    HardwareSample,
    LifecycleEvent,
    ModelMetric,
    RunSession,
    TrainingStep,
)


class Recorder:
    """Buffer rows by table and commit each group of observations atomically."""

    def __init__(self, connection: Connection, session_id: str):
        self._connection = connection
        self.session_id = session_id
        self._rows: dict[type[Base], list[dict[str, Any]]] = defaultdict(list)

    def append(self, record: Observation, received_ns: int) -> None:
        row: dict[str, Any] = {
            "session_id": self.session_id,
            "received_ns": received_ns,
        }
        if isinstance(record, ModelSample):
            row.update(
                event_time_ns=record.event_time_ns,
                global_step=record.global_step,
                phase=record.phase,
            )
            for key, value in record.metrics.items():
                self._rows[ModelMetric].append({**row, "metric": key, "value": value})
            return

        if isinstance(record, Snapshot):
            row.update(
                sample_begin_ns=record.sample_begin_ns,
                sample_end_ns=record.sample_end_ns,
            )
            row.update(asdict(record.hardware))
            self._rows[HardwareSample].append(row)
            return

        row.update(asdict(record))
        if isinstance(record, Step):
            self._rows[TrainingStep].append(row)
        elif isinstance(record, CudaPeak):
            self._rows[CudaPeakRecord].append(row)
        else:
            self._rows[LifecycleEvent].append(row)

    def commit(self, *, finished: bool = False) -> None:
        if not self._rows and not finished:
            return

        # Detach the batch so shutdown cannot retry a failed transaction.
        batch = self._rows
        self._rows = defaultdict(list)
        with self._connection.begin():
            for table, rows in batch.items():
                self._connection.execute(insert(table), rows)
            if finished:
                self._connection.execute(
                    update(RunSession)
                    .where(RunSession.session_id == self.session_id)
                    .values(finished_ns=perf_counter_ns())
                )


@contextmanager
def recording(
    path: Path, session_id: str, pid: int, config: MonitorConfig
) -> Generator[Recorder]:
    """Store absolute monotonic nanoseconds. Subtract origin_ns for the session timeline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(path)), poolclass=NullPool)
    with engine.connect() as connection:
        with connection.begin():
            connection.exec_driver_sql("PRAGMA journal_mode=WAL")
            Base.metadata.create_all(connection)
            connection.execute(
                insert(RunSession),
                {
                    "session_id": session_id,
                    "started_utc_ns": time_ns(),
                    "origin_ns": perf_counter_ns(),
                    "trainer_pid": pid,
                    "config": asdict(config),
                },
            )
        recorder = Recorder(connection, session_id)
        finished = False
        try:
            yield recorder
            finished = True
        finally:
            recorder.commit(finished=finished)
