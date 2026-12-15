from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    sample_seconds: float = 0.5
    model_steps: int = 50
    commit_seconds: float = 2.0
    queue_capacity: int = 4096
    commit_rows: int = 256
    gpu: str | None = None

    def __post_init__(self) -> None:
        for seconds in (self.sample_seconds, self.commit_seconds):
            if not isfinite(seconds) or seconds < 0.001:
                raise ValueError("Monitoring intervals must be at least 1 ms")
        if self.model_steps < 0 or min(self.queue_capacity, self.commit_rows) < 1:
            raise ValueError("Use nonnegative model_steps and positive buffer sizes")
