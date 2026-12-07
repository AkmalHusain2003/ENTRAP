"""Thread-safe opt-in timing and counter collection for ENTRAP stages."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from threading import Lock
from time import perf_counter


class ExecutionProfiler:
    """Collect cumulative stage timings and integer counters when profiling is enabled."""

    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self._times = defaultdict(float)
        self._counts = defaultdict(int)
        self._lock = Lock()

    @contextmanager
    def measure(self, name):
        """Measure one named operation without changing its execution path."""
        if not self.enabled:
            yield
            return
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            with self._lock:
                self._times[str(name)] += elapsed

    def increment(self, name, value=1):
        """Increment a named operation counter."""
        if not self.enabled:
            return
        with self._lock:
            self._counts[str(name)] += int(value)

    def add_time(self, name, seconds):
        """Add externally measured elapsed time to a named stage."""
        if not self.enabled:
            return
        with self._lock:
            self._times[str(name)] += float(seconds)


    def merge(self, report):
        """Merge timings and counters returned by one independent worker."""
        if not self.enabled or not report or not report.get("enabled", False):
            return
        with self._lock:
            for name, value in report.get("timings_seconds", {}).items():
                self._times[str(name)] += float(value)
            for name, value in report.get("counts", {}).items():
                self._counts[str(name)] += int(value)

    def report(self):
        """Return a stable plain-dictionary snapshot of collected timings and counters."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "timings_seconds": dict(sorted(self._times.items())),
                "counts": dict(sorted(self._counts.items())),
            }
