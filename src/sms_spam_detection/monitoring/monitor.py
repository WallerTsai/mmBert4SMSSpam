import multiprocessing as mp
import os
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from pathlib import Path
from queue import Empty, Full
from threading import Event
from time import monotonic, perf_counter_ns

from sms_spam_detection.error_log import log_errors, preserve_error

from .config import MonitorConfig
from .events import Observation, Snapshot
from .hardware import hardware_sampler

type Publish = Callable[[Observation], None]


def _sample(queue: Queue, stop: Event, pid: int, config: MonitorConfig) -> None:
    with hardware_sampler(pid, config.gpu) as collect:
        period = round(config.sample_seconds * 1e9)
        deadline = perf_counter_ns()
        while not stop.is_set():
            begin = perf_counter_ns()
            hardware = collect()
            queue.put(Snapshot(begin, perf_counter_ns(), hardware), timeout=2)
            now = perf_counter_ns()
            # Skip missed ticks instead of issuing a burst of stale readings.
            deadline += ((now - deadline) // period + 1) * period
            stop.wait((deadline - now) / 1e9)
    queue.put("sampler_done", timeout=2)


def _run(
    path: Path,
    session: str,
    pid: int,
    config: MonitorConfig,
    queue: Queue,
    ready: Connection,
) -> None:
    with log_errors(path.parent, "Monitoring"):
        _record(path, session, pid, config, queue, ready)


def _record(
    path: Path,
    session: str,
    pid: int,
    config: MonitorConfig,
    queue: Queue,
    ready: Connection,
) -> None:
    from .storage import recording

    stop = Event()
    parent = mp.parent_process()
    with (
        recording(path, session, pid, config) as store,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        sampler = pool.submit(_sample, queue, stop, pid, config)
        pending = 0
        deadline = monotonic() + config.commit_seconds
        try:
            while True:
                if sampler.done():
                    sampler.result()
                if parent is not None and not parent.is_alive():
                    raise RuntimeError("Training process exited unexpectedly")
                try:
                    record = queue.get(timeout=max(0, min(0.5, deadline - monotonic())))
                except Empty:
                    pass
                else:
                    if record is None:
                        # FIFO is per producer. Wait for the sampler's own final marker.
                        stop.set()
                    elif record == "sampler_done":
                        sampler.result()
                        break
                    else:
                        store.append(record, perf_counter_ns())
                        pending += 1
                        if not ready.closed:
                            ready.send(True)
                            ready.close()
                if pending >= config.commit_rows or monotonic() >= deadline:
                    store.commit()
                    pending = 0
                    deadline = monotonic() + config.commit_seconds
        finally:
            stop.set()
            queue.cancel_join_thread()


@contextmanager
def monitoring(path: Path, session: str, config: MonitorConfig) -> Generator[Publish]:
    """Start sampling before training. A sustained backlog or writer failure is fatal."""
    context = mp.get_context("spawn")
    queue = context.Queue(config.queue_capacity)
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_run, args=(path, session, os.getpid(), config, queue, writer)
    )
    process.start()
    writer.close()

    def send(record: Observation | None) -> None:
        if not process.is_alive():
            raise RuntimeError(f"Monitor exited with code {process.exitcode}")
        try:
            queue.put(record, timeout=2)
        except Full as exc:
            raise RuntimeError("Monitoring queue remained full for 2 seconds") from exc

    def stop() -> None:
        if process.is_alive():
            send(None)
            process.join(15)
        if process.exitcode != 0:
            raise RuntimeError(
                f"Monitor did not finish successfully ({process.exitcode=})"
            )

    try:
        if not reader.poll(60):
            raise TimeoutError("Monitor failed to start within 60 seconds")
        try:
            reader.recv()
        except EOFError as exc:
            raise RuntimeError("Monitor failed during initialization") from exc
        try:
            yield send
        except BaseException as error:
            with preserve_error(error):
                stop()
            raise
        else:
            stop()
    finally:
        reader.close()
        queue.cancel_join_thread()
        queue.close()
        if process.is_alive():
            process.kill()
        process.join()
        process.close()
