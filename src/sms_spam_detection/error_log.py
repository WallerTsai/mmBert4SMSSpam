import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def log_errors(run_dir: Path, role: str) -> Generator[None]:
    """Append failures independently of the monitoring queue and database."""
    try:
        yield
    except (Exception, KeyboardInterrupt) as error:
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / "errors.log").open("a", encoding="utf-8") as stream:
                handler = logging.StreamHandler(stream)
                handler.setFormatter(
                    logging.Formatter(
                        "%(asctime)s [%(processName)s:%(process)d] %(message)s"
                    )
                )
                logger = logging.getLogger(__name__)
                logger.propagate = False
                logger.addHandler(handler)
                try:
                    logger.exception("%s failed", role)
                finally:
                    logger.removeHandler(handler)
        except OSError as log_error:
            error.add_note(f"Could not write errors.log: {log_error}")
        raise


@contextmanager
def preserve_error(error: BaseException) -> Generator[None]:
    """Keep a secondary monitoring failure attached to the original exception."""
    try:
        yield
    except (RuntimeError, OSError, ValueError) as secondary:
        error.add_note(f"Monitoring also failed: {secondary!r}")
