"""Process-local Prometheus metrics for the pruning service."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from .models import PruneResult, Status

LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 180, 300)


class ServiceMetrics:
    content_type = CONTENT_TYPE_LATEST

    def __init__(self, backend: str) -> None:
        registry = self.registry = CollectorRegistry()
        self.backend = backend
        self.requests = Counter(
            "lessiswise_prune_requests",
            "Prune requests by outcome after validation and authentication.",
            ("backend", "mode", "outcome"),
            registry=registry,
        )
        for mode in ("passages", "words"):
            for outcome in (*Status, "overloaded", "cancelled", "error", "invalid"):
                self.requests.labels(backend, mode, outcome)
        self.http_requests = Counter(
            "lessiswise_prune_http_requests",
            "HTTP requests to the pruning route by response status code.",
            ("backend", "status"),
            registry=registry,
        )
        self.request_duration = Histogram(
            "lessiswise_prune_duration_seconds",
            "Time until the pruning HTTP response is ready, including queue wait.",
            ("backend", "status"),
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.active = Gauge(
            "lessiswise_active_requests",
            "Pruning requests currently being processed by the worker.",
            ("backend",),
            registry=registry,
        ).labels(backend)
        self.queued = Gauge(
            "lessiswise_queued_requests",
            "Pruning requests waiting for a worker.",
            ("backend",),
            registry=registry,
        ).labels(backend)
        self.queue_wait = Histogram(
            "lessiswise_queue_wait_seconds",
            "Time from submission to the Flash worker starting processing.",
            ("backend",),
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ).labels(backend)
        self.processing_duration = Histogram(
            "lessiswise_processing_duration_seconds",
            "Pruning worker processing time excluding the queue.",
            ("backend",),
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ).labels(backend)
        self.attempts = Counter(
            "lessiswise_provider_attempts",
            "Provider attempts recorded in returned pruning results.",
            ("backend",),
            registry=registry,
        ).labels(backend)
        tokens = Counter(
            "lessiswise_provider_tokens",
            "Tokens reported by the provider in returned pruning results.",
            ("backend", "direction"),
            registry=registry,
        )
        self.input_tokens = tokens.labels(backend, "input")
        self.output_tokens = tokens.labels(backend, "output")

    def scrape(self) -> bytes:
        return generate_latest(self.registry)

    def finish_http_request(self, status: int, seconds: float) -> None:
        self.http_requests.labels(self.backend, str(status)).inc()
        self.request_duration.labels(self.backend, str(status)).observe(seconds)

    def finish_request(self, mode: str, outcome: str, result: PruneResult | None) -> None:
        self.requests.labels(self.backend, mode, outcome).inc()
        if result is not None:
            self.attempts.inc(result.stats.attempts)
            for usage in result.stats.usage:
                if usage.input_tokens is not None:
                    self.input_tokens.inc(usage.input_tokens)
                if usage.output_tokens is not None:
                    self.output_tokens.inc(usage.output_tokens)

    @contextmanager
    def processing(self) -> Iterator[None]:
        with self.active.track_inprogress(), self.processing_duration.time():
            yield

    def run_queued[T](self, operation: Callable[[], T], submitted: float) -> T:
        self.queued.dec()
        self.queue_wait.observe(time.monotonic() - submitted)
        with self.processing():
            return operation()
