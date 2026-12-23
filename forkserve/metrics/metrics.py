"""Prometheus snapshots isolated from the process default registry."""

import threading

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from forkserve.engine.types import EngineStats

_COUNTERS = (
    "steps",
    "computed_prefill_tokens",
    "prompt_tokens",
    "cached_prompt_tokens",
    "output_tokens",
    "cow_copies",
    "evictions",
    "preemptions",
    "parks",
    "dedupes",
    "follower_skips",
    "forks",
    "failed_requests",
)
_GAUGES = (
    "running",
    "waiting",
    "sessions",
    "free_blocks",
    "cached_blocks",
    "referenced_blocks",
    "peak_referenced_blocks",
)


class Metrics:
    """Export cumulative engine totals and current values without shared registries."""

    def __init__(self) -> None:
        self._registry = CollectorRegistry()
        self._lock = threading.Lock()
        self._counters = {
            name: Counter(f"forkserve_{name}", name.replace("_", " "), registry=self._registry)
            for name in _COUNTERS
        }
        self._gauges = {
            name: Gauge(f"forkserve_{name}", name.replace("_", " "), registry=self._registry)
            for name in _GAUGES
        }
        self._values = dict.fromkeys(_COUNTERS, 0)
        self._hit_rate = Gauge(
            "forkserve_prefix_cache_hit_rate", "Cached prompt fraction", registry=self._registry
        )
        self._ttft = Histogram(
            "forkserve_ttft_seconds", "Time to first token", registry=self._registry
        )
        self._inter_token = Histogram(
            "forkserve_inter_token_seconds", "Inter-token latency", registry=self._registry
        )

    def observe_stats(self, stats: EngineStats) -> None:
        """Advance counters monotonically and replace gauges with the latest snapshot."""
        with self._lock:
            for name, counter in self._counters.items():
                value = getattr(stats, name)
                delta = max(0, value - self._values[name])
                counter.inc(delta)
                self._values[name] = max(self._values[name], value)
            for name, gauge in self._gauges.items():
                gauge.set(getattr(stats, name))
            self._hit_rate.set(
                stats.cached_prompt_tokens / stats.prompt_tokens if stats.prompt_tokens else 0.0
            )

    def observe_ttft(self, seconds: float) -> None:
        """Record one time-to-first-token observation in seconds."""
        self._ttft.observe(seconds)

    def observe_inter_token(self, seconds: float) -> None:
        """Record one inter-token observation in seconds."""
        self._inter_token.observe(seconds)

    def render(self) -> bytes:
        """Render this instance's registry in Prometheus text format."""
        with self._lock:
            return generate_latest(self._registry)
