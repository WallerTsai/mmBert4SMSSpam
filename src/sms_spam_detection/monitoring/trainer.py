from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from time import perf_counter_ns
from typing import Any

import torch
from transformers import (
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from sms_spam_detection.error_log import preserve_error

from .events import CudaPeak, Event, ModelSample, Observation, Step
from .model import ModelStats
from .monitor import Publish

type Decode = Callable[[list[float]], Observation]


class _Transfers:
    """Keep CUDA copies alive until their stream reaches the recorded event."""

    def __init__(self, publish: Publish):
        self.publish = publish
        self.pending: deque[tuple[torch.cuda.Event, torch.Tensor, Decode]] = deque()

    def submit(self, values: torch.Tensor, decode: Decode) -> None:
        if not values.is_cuda:
            self.publish(decode(values.tolist()))
            return
        host = torch.empty_like(values, device="cpu", pin_memory=True)
        host.copy_(values, non_blocking=True)
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(values.device))
        self.pending.append((done, host, decode))
        self.drain()

    def drain(self, *, finish: bool = False) -> None:
        while self.pending:
            done, host, decode = self.pending[0]
            if finish or len(self.pending) >= 64:
                done.synchronize()
            elif not done.query():
                break
            self.pending.popleft()
            self.publish(decode(host.tolist()))


class TrainingObserver(TrainerCallback):
    def __init__(self, publish: Publish, model_steps: int):
        self.publish = publish
        self.model_steps = model_steps
        self.transfers = _Transfers(publish)
        self.stats: ModelStats | None = None
        self.grad_norm: torch.Tensor | None = None
        self.loss: torch.Tensor | None = None
        self.skipped = False

    def event(self, name: str, state: TrainerState) -> None:
        self.publish(Event(perf_counter_ns(), state.global_step, state.epoch, name))

    def _model_sample(
        self, step: int, phase: str, metrics: dict[str, torch.Tensor]
    ) -> None:
        timestamp = perf_counter_ns()
        keys = tuple(metrics)

        def decode(values: list[float]) -> ModelSample:
            return ModelSample(
                timestamp, step, phase, dict(zip(keys, values, strict=True))
            )

        self.transfers.submit(torch.stack(tuple(metrics.values())), decode)

    def _record_peak(self, device: torch.device, step: int, event: str) -> None:
        if device.type == "cuda":
            self.publish(
                CudaPeak(
                    perf_counter_ns(),
                    step,
                    event,
                    torch.cuda.max_memory_allocated(device),
                    torch.cuda.max_memory_reserved(device),
                )
            )

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._record_peak(args.device, state.global_step, "log")

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)
        event = "resume_begin" if state.global_step else "train_begin"
        self.event(event, state)
        self._record_peak(args.device, state.global_step, event)
        if self.model_steps:
            self.stats = ModelStats(kwargs["model"])
            self._model_sample(state.global_step, "initial", self.stats.snapshot())

    def on_epoch_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.event("epoch_begin", state)

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.begin = perf_counter_ns()
        self.loss = None
        self.tokens: torch.Tensor | None = None
        self.batch_size = self.positions = 0
        self.sample_update = bool(
            self.model_steps and (state.global_step + 1) % self.model_steps == 0
        )
        self.lr = kwargs["optimizer"].param_groups[0]["lr"]

    def batch(self, mask: torch.Tensor, loss: torch.Tensor) -> None:
        self.batch_size += mask.shape[0]
        self.positions += mask.numel()
        tokens = mask.sum()
        self.tokens = tokens if self.tokens is None else self.tokens + tokens
        self.loss = loss if self.loss is None else self.loss + loss

    def on_optimizer_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.skipped = kwargs["optimizer"].step_was_skipped
        if self.sample_update and self.stats:
            self._model_sample(
                state.global_step + 1, "update", self.stats.after_update()
            )

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        end = perf_counter_ns()
        assert (
            self.loss is not None
            and self.tokens is not None
            and self.grad_norm is not None
        )
        device = self.loss.device
        allocated = reserved = None
        if device.type == "cuda":
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
        step, epoch = state.global_step, state.epoch
        size, positions = self.batch_size, self.positions
        begin, lr, skipped = self.begin, self.lr, self.skipped

        def decode(values: list[float]) -> Step:
            loss, grad, valid = values
            return Step(
                end,
                step,
                epoch,
                begin,
                loss,
                lr,
                grad,
                size,
                int(valid),
                positions - int(valid),
                allocated,
                reserved,
                skipped,
            )

        self.transfers.submit(
            torch.stack(
                (
                    self.loss.float(),
                    self.grad_norm.float(),
                    self.tokens.to(device, dtype=torch.float32),
                )
            ),
            decode,
        )

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.event("epoch_end", state)
        if self.stats:
            self._model_sample(state.global_step, "epoch_end", self.stats.snapshot())
        self.transfers.drain(finish=True)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._record_peak(args.device, state.global_step, "train_end")
        self.event("train_end", state)


class ObservedTrainer(Trainer):
    """Capture Trainer's returned losses and pre-clip norm without changing its logging cadence."""

    def __init__(self, *, observer: TrainingObserver, **kwargs: Any):
        super().__init__(**kwargs)
        self.observer = observer
        self.add_callback(observer)

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        mask = inputs["attention_mask"]
        loss = super().training_step(model, inputs, num_items_in_batch)
        self.observer.batch(mask, loss.detach())
        return loss

    def _clip_grad_norm(self, model: torch.nn.Module) -> torch.Tensor:
        if self.observer.sample_update and self.observer.stats:
            self.observer.stats.before_update()
        return super()._clip_grad_norm(model)

    def _get_grad_norm(
        self, model: torch.nn.Module, grad_norm: torch.Tensor | None = None
    ) -> torch.Tensor:
        if grad_norm is None and self.observer.sample_update and self.observer.stats:
            self.observer.stats.before_update()
        norm = super()._get_grad_norm(model, grad_norm)
        self.observer.grad_norm = norm.detach()
        return norm

    @contextmanager
    def _phase(self, name: str) -> Generator[None]:
        self.observer.event(f"{name}_begin", self.state)
        try:
            yield
        except BaseException as error:
            with preserve_error(error):
                self.observer.event(f"{name}_error", self.state)
            raise
        self.observer.event(f"{name}_end", self.state)

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        with self._phase("evaluation"):
            return super().evaluate(*args, **kwargs)

    def _save_checkpoint(self, model: torch.nn.Module, trial: Any) -> None:
        with self._phase("save"):
            super()._save_checkpoint(model, trial)

    def _load_from_checkpoint(
        self, resume_from_checkpoint: str, model: torch.nn.Module | None = None
    ) -> None:
        with self._phase("load"):
            super()._load_from_checkpoint(resume_from_checkpoint, model)

    def _load_best_model(self) -> None:
        with self._phase("load_best"):
            super()._load_best_model()
