import warnings
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import psutil


@dataclass(frozen=True, slots=True)
class Hardware:
    """System I/O counters are cumulative. Process CPU can exceed 100%."""

    system_cpu_percent: float | None
    process_cpu_percent: float | None
    system_ram_used_bytes: int | None
    process_rss_bytes: int | None
    disk_read_bytes: int | None
    disk_write_bytes: int | None
    network_received_bytes: int | None
    network_sent_bytes: int | None
    gpu_device_id: str | None = None
    gpu_utilization_percent: int | None = None
    gpu_memory_used_bytes: int | None = None
    gpu_power_w: float | None = None
    gpu_power_limit_w: float | None = None
    gpu_core_clock_mhz: int | None = None
    gpu_memory_clock_mhz: int | None = None
    gpu_temperature_c: int | None = None
    gpu_throttled: bool | None = None


type _GpuReader = Callable[[], dict[str, Any]]


def _query[T](error: type[Exception], fn: Callable[..., T], *args: Any) -> T | None:
    try:
        return fn(*args)
    except error, OSError:
        return None


def _nvidia(device: str, stack: ExitStack) -> _GpuReader:
    import pynvml as nv

    try:
        nv.nvmlInit()
        stack.callback(nv.nvmlShutdown)
        if device.isdecimal():
            handle = nv.nvmlDeviceGetHandleByIndex(int(device))
        else:
            uuid = device if device.startswith(("GPU-", "MIG-")) else f"GPU-{device}"
            handle = nv.nvmlDeviceGetHandleByUUID(uuid)
    except nv.NVMLError as exc:
        raise OSError(str(exc)) from exc

    def get[T](fn: Callable[..., T], *args: int) -> T | None:
        return _query(nv.NVMLError, fn, handle, *args)

    device_id = get(nv.nvmlDeviceGetUUID) or device

    def sample() -> dict[str, Any]:
        usage = get(nv.nvmlDeviceGetUtilizationRates)
        memory = get(nv.nvmlDeviceGetMemoryInfo)
        power = get(nv.nvmlDeviceGetPowerUsage)
        limit = get(nv.nvmlDeviceGetEnforcedPowerLimit)
        events = get(nv.nvmlDeviceGetCurrentClocksEventReasons)
        return {
            "gpu_device_id": f"nvidia:{device_id}",
            "gpu_utilization_percent": usage.gpu if usage is not None else None,
            "gpu_memory_used_bytes": memory.used if memory is not None else None,
            "gpu_power_w": power / 1000 if power is not None else None,
            "gpu_power_limit_w": limit / 1000 if limit is not None else None,
            "gpu_core_clock_mhz": get(
                nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_GRAPHICS
            ),
            "gpu_memory_clock_mhz": get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_MEM),
            "gpu_temperature_c": get(
                nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU
            ),
            "gpu_throttled": None
            if events is None
            else bool(events & ~nv.nvmlClocksEventReasonGpuIdle),
        }

    return sample


def _amd(device: str, stack: ExitStack) -> _GpuReader:
    import amdsmi as smi

    try:
        smi.amdsmi_init()
        stack.callback(smi.amdsmi_shut_down)
        handle = smi.amdsmi_get_processor_handles()[int(device)]
    except (smi.AmdSmiLibraryException, IndexError) as exc:
        raise OSError(str(exc)) from exc

    def get[T](fn: Callable[..., T], *args: Any) -> T | None:
        return _query(smi.AmdSmiLibraryException, fn, handle, *args)

    device_id = get(smi.amdsmi_get_gpu_device_uuid) or device

    def sample() -> dict[str, Any]:
        metrics = get(smi.amdsmi_get_gpu_metrics_info) or {}
        power = get(smi.amdsmi_get_power_info) or {}
        limit = power.get("power_limit")

        def metric(*keys: str) -> int | None:
            # AMD SMI returns the string "N/A" for unsupported metrics.
            for key in keys:
                value = metrics.get(key)
                if isinstance(value, int):
                    return value
            return None

        throttled = metric("throttle_status", "indep_throttle_status")
        return {
            "gpu_device_id": f"amd:{device_id}",
            "gpu_utilization_percent": metric("average_gfx_activity"),
            "gpu_memory_used_bytes": get(
                smi.amdsmi_get_gpu_memory_usage, smi.AmdSmiMemoryType.VRAM
            ),
            "gpu_power_w": metric("current_socket_power", "average_socket_power"),
            "gpu_power_limit_w": limit / 1_000_000 if isinstance(limit, int) else None,
            "gpu_core_clock_mhz": metric("current_gfxclk", "average_gfxclk_frequency"),
            "gpu_memory_clock_mhz": metric("current_uclk", "average_uclk_frequency"),
            "gpu_temperature_c": metric("temperature_edge", "temperature_hotspot"),
            "gpu_throttled": bool(throttled) if throttled is not None else None,
        }

    return sample


@contextmanager
def hardware_sampler(pid: int, gpu: str | None) -> Iterator[Callable[[], Hardware]]:
    """Prime CPU counters and yield a nonblocking reader for use on this thread."""
    with ExitStack() as stack:
        read_gpu = None
        if gpu is not None:
            vendor, _, device = gpu.partition(":")
            if vendor == "nvidia" and device:
                backend = _nvidia
            elif vendor == "amd" and device.isdecimal():
                backend = _amd
            else:
                raise ValueError(f"Invalid GPU selector: {gpu!r}")
            try:
                read_gpu = backend(device, stack)
            except (ImportError, OSError) as exc:
                warnings.warn(
                    f"GPU monitoring unavailable for {gpu}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        process = _query(psutil.Error, psutil.Process, pid)
        _query(psutil.Error, psutil.cpu_percent)
        if process is not None:
            _query(psutil.Error, process.cpu_percent)

        def sample() -> Hardware:
            cpu = _query(psutil.Error, psutil.cpu_percent)
            process_cpu = memory = None
            if process is not None:
                process_cpu = _query(psutil.Error, process.cpu_percent)
                memory = _query(psutil.Error, process.memory_info)
            ram = _query(psutil.Error, psutil.virtual_memory)
            disk = _query(psutil.Error, psutil.disk_io_counters)
            network = _query(psutil.Error, psutil.net_io_counters)
            return Hardware(
                system_cpu_percent=cpu,
                process_cpu_percent=process_cpu,
                system_ram_used_bytes=ram.used if ram else None,
                process_rss_bytes=memory.rss if memory else None,
                disk_read_bytes=disk.read_bytes if disk else None,
                disk_write_bytes=disk.write_bytes if disk else None,
                network_received_bytes=network.bytes_recv if network else None,
                network_sent_bytes=network.bytes_sent if network else None,
                **(read_gpu() if read_gpu else {}),
            )

        yield sample
