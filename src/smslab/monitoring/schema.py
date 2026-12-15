from math import isnan
from typing import Any

from sqlalchemy import JSON, Float, Index
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class _Metric(Float):
    """Keep NaN distinct from an unavailable value (SQL NULL) in SQLite."""

    cache_ok = True

    def bind_processor(self, dialect: Dialect):
        return encode_metric

    def result_processor(self, dialect: Dialect, coltype: Any):
        return float


def encode_metric(value: float) -> float | str:
    return "NaN" if isnan(value) else value


class RunSession(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(primary_key=True)
    started_utc_ns: Mapped[int]
    origin_ns: Mapped[int]
    trainer_pid: Mapped[int]
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    finished_ns: Mapped[int | None]


class _LogRecord:
    # SQLite already supplies rowid on these append-only tables, including older runs.
    rowid: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str]
    received_ns: Mapped[int]
    event_time_ns: Mapped[int]
    global_step: Mapped[int]


class LifecycleEvent(_LogRecord, Base):
    __tablename__ = "events"

    epoch: Mapped[float | None]
    name: Mapped[str]


class CudaPeakRecord(_LogRecord, Base):
    __tablename__ = "cuda_peaks"

    event: Mapped[str]
    max_memory_allocated_bytes: Mapped[int]
    max_memory_reserved_bytes: Mapped[int]


class TrainingStep(Base):
    __tablename__ = "steps"

    session_id: Mapped[str] = mapped_column(primary_key=True)
    received_ns: Mapped[int]
    event_time_ns: Mapped[int]
    global_step: Mapped[int] = mapped_column(primary_key=True)
    epoch: Mapped[float] = mapped_column(_Metric)
    begin_ns: Mapped[int]
    loss: Mapped[float] = mapped_column(_Metric)
    learning_rate: Mapped[float] = mapped_column(_Metric)
    grad_norm: Mapped[float] = mapped_column(_Metric)
    batch_size: Mapped[int]
    valid_tokens: Mapped[int]
    padding_tokens: Mapped[int]
    allocated_bytes: Mapped[int | None]
    reserved_bytes: Mapped[int | None]
    update_skipped: Mapped[bool]


class ModelMetric(_LogRecord, Base):
    __tablename__ = "model_metrics"
    __table_args__ = (Index("model_step", "session_id", "global_step"),)

    phase: Mapped[str]
    metric: Mapped[str]
    value: Mapped[float] = mapped_column(_Metric)


class HardwareSample(Base):
    __tablename__ = "hardware"

    session_id: Mapped[str] = mapped_column(primary_key=True)
    received_ns: Mapped[int]
    sample_begin_ns: Mapped[int] = mapped_column(primary_key=True)
    sample_end_ns: Mapped[int]
    system_cpu_percent: Mapped[float | None]
    process_cpu_percent: Mapped[float | None]
    system_ram_used_bytes: Mapped[int | None]
    process_rss_bytes: Mapped[int | None]
    disk_read_bytes: Mapped[int | None]
    disk_write_bytes: Mapped[int | None]
    network_received_bytes: Mapped[int | None]
    network_sent_bytes: Mapped[int | None]
    gpu_device_id: Mapped[str | None]
    gpu_utilization_percent: Mapped[int | None]
    gpu_memory_used_bytes: Mapped[int | None]
    gpu_power_w: Mapped[float | None]
    gpu_power_limit_w: Mapped[float | None]
    gpu_core_clock_mhz: Mapped[int | None]
    gpu_memory_clock_mhz: Mapped[int | None]
    gpu_temperature_c: Mapped[int | None]
    gpu_throttled: Mapped[bool | None]
