"""Resource-aware execution helpers (CPU, RAM, disk)."""

from __future__ import annotations

import gc
import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import psutil

from src.config import LOGS_DIR, ensure_directories


@dataclass
class ResourceSnapshot:
    timestamp: float
    cpu_percent: float
    ram_total_gb: float
    ram_available_gb: float
    ram_used_gb: float
    process_rss_gb: float
    disk_free_gb: float
    disk_total_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def snapshot(path: Path | None = None) -> ResourceSnapshot:
    """Capture current system and process resource usage."""
    vm = psutil.virtual_memory()
    disk_path = path or Path.cwd()
    # On Windows, use drive root for disk usage.
    root = Path(disk_path.anchor) if disk_path.anchor else Path(disk_path.drive + "\\")
    try:
        du = psutil.disk_usage(str(root))
    except Exception:
        du = psutil.disk_usage(str(Path.cwd()))
    proc = psutil.Process()
    snap = ResourceSnapshot(
        timestamp=time.time(),
        cpu_percent=float(psutil.cpu_percent(interval=0.1)),
        ram_total_gb=vm.total / (1024**3),
        ram_available_gb=vm.available / (1024**3),
        ram_used_gb=vm.used / (1024**3),
        process_rss_gb=proc.memory_info().rss / (1024**3),
        disk_free_gb=du.free / (1024**3),
        disk_total_gb=du.total / (1024**3),
    )
    return snap


def check_memory(min_free_gb: float = 1.5) -> tuple[bool, ResourceSnapshot]:
    """Return (ok, snapshot). ok=False if available RAM below reserve."""
    snap = snapshot()
    return snap.ram_available_gb >= float(min_free_gb), snap


def release_memory() -> None:
    """Drop unreferenced objects and force garbage collection."""
    gc.collect()


def require_memory(
    min_free_gb: float = 1.5,
    context: str = "",
    *,
    retries: int = 2,
    retry_sleep_sec: float = 3.0,
) -> ResourceSnapshot:
    """Raise RuntimeError if free RAM is insufficient after brief GC retries."""
    import time as _time

    last = snapshot()
    for attempt in range(max(1, retries + 1)):
        release_memory()
        ok, last = check_memory(min_free_gb)
        if ok:
            return last
        if attempt < retries:
            _time.sleep(retry_sleep_sec)
    msg = (
        f"Insufficient free RAM: {last.ram_available_gb:.2f} GB available, "
        f"need >= {min_free_gb:.2f} GB"
    )
    if context:
        msg = f"{msg} [{context}]"
    raise RuntimeError(msg)


@contextmanager
def timed_stage(
    name: str,
    *,
    min_free_gb: float | None = 1.5,
    log: bool = True,
) -> Iterator[dict[str, Any]]:
    """Context manager measuring wall time and memory around a stage."""
    ensure_directories()
    info: dict[str, Any] = {"name": name, "status": "RUNNING"}
    if min_free_gb is not None:
        try:
            before = require_memory(min_free_gb, context=name)
        except RuntimeError as exc:
            info["status"] = "SKIPPED"
            info["error"] = str(exc)
            info["before"] = snapshot().to_dict()
            if log:
                _append_log(info)
            raise
    else:
        before = snapshot()

    info["before"] = before.to_dict()
    t0 = time.perf_counter()
    try:
        yield info
        info["status"] = "COMPLETED"
    except Exception as exc:  # noqa: BLE001 — record then re-raise
        info["status"] = "FAILED"
        info["error"] = repr(exc)
        raise
    finally:
        info["elapsed_sec"] = time.perf_counter() - t0
        after = snapshot()
        info["after"] = after.to_dict()
        info["delta_process_rss_gb"] = after.process_rss_gb - before.process_rss_gb
        release_memory()
        if log:
            _append_log(info)


def _append_log(info: dict[str, Any]) -> None:
    ensure_directories()
    path = LOGS_DIR / "resource_monitor.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")


def format_snapshot(snap: ResourceSnapshot) -> str:
    return (
        f"CPU={snap.cpu_percent:.0f}% | "
        f"RAM avail={snap.ram_available_gb:.2f}/{snap.ram_total_gb:.2f} GB | "
        f"proc={snap.process_rss_gb:.2f} GB | "
        f"disk free={snap.disk_free_gb:.1f} GB"
    )
