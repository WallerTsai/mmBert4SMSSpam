from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .hardware import Hardware


@dataclass(frozen=True, slots=True)
class Event:
    event_time_ns: int
    global_step: int
    epoch: float | None
    name: str


@dataclass(frozen=True, slots=True)
class Step:
    event_time_ns: int
    global_step: int
    epoch: float
    begin_ns: int
    loss: float
    learning_rate: float
    grad_norm: float
    batch_size: int
    valid_tokens: int
    padding_tokens: int
    allocated_bytes: int | None
    reserved_bytes: int | None
    update_skipped: bool


@dataclass(frozen=True, slots=True)
class ModelSample:
    event_time_ns: int
    global_step: int
    phase: str
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class Snapshot:
    sample_begin_ns: int
    sample_end_ns: int
    hardware: Hardware


@dataclass(frozen=True, slots=True)
class CudaPeak:
    event_time_ns: int
    global_step: int
    event: str
    max_memory_allocated_bytes: int
    max_memory_reserved_bytes: int


type Observation = Event | Step | ModelSample | Snapshot | CudaPeak
