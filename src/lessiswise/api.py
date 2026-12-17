"""Versioned HTTP interface for pipelines that run outside LessIsWise."""

import asyncio
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from secrets import compare_digest
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator
from starlette.types import Message

from . import __version__
from .accounting import TargetProfile
from .engine import AsyncPruner, Pruner
from .errors import ConfigurationError, ValidationError
from .models import ExecutionLimits, PruneResult, PruneStats, SourceMapEntry, SourceRange, Status
from .policy import RAG_MODES, Granularity, PruningPolicy
from .providers import (
    OpenAIDecisionsProvider,
    OpenAIPassageProvider,
    PerplexityDecisionsProvider,
)
from .providers.flash import FlashV13Isolated, FlashV13IsolatedProvider

if TYPE_CHECKING:
    from .metrics import ServiceMetrics

type Backend = Literal["openai", "perplexity", "flash"]
MAX_TEXT_CHARS = 100_000
MAX_REQUEST_BYTES = 1_000_000
API_LIMITS = ExecutionLimits(max_provider_requests=128, timeout_seconds=60, deadline_seconds=180)


class ProtectedRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: Annotated[StrictInt, Field(ge=0)]
    end: Annotated[StrictInt, Field(gt=0)]


class PruneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]
    mode: Literal["passages"] = "passages"
    granularity: Granularity | None = None
    min_sources: Annotated[
        StrictInt | None,
        Field(ge=0, description="RAG source minimum before refinement (default 2)."),
    ] = None
    source_ids: Annotated[
        tuple[str, ...] | None,
        Field(
            description="One ID per paragraph or fenced block. Repeat IDs for the same document."
        ),
    ] = None
    goal: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=2000,
            description="Optional downstream goal; enables task-focused extractive pruning.",
        ),
    ] = None
    max_output_tokens: Annotated[
        StrictInt | None,
        Field(
            default=None,
            ge=1,
            description=(
                "Output token target. Check budget_pruning.exact_counter and budget_met. "
                "Without a configured tokenizer the count is estimated."
            ),
        ),
    ] = None
    min_keep_probability: Annotated[
        float,
        Field(
            default=1.0,
            ge=0.0,
            le=1.0,
            description=(
                "Safety floor for max_output_tokens (default 1.0, lower e.g. "
                "to 0.95 so spans at or above that keep probability are never dropped for budget)."
            ),
        ),
    ] = 1.0
    remove_boilerplate: StrictBool = True
    remove_contact_details: StrictBool = False
    thorough: Annotated[StrictBool, Field(description="Verify proposed passage edits.")] = False
    protected_ranges: Annotated[tuple[ProtectedRange, ...], Field(max_length=1024)] = ()
    include_decisions: StrictBool = False

    @model_validator(mode="after")
    def validate_input(self) -> Self:
        if not self.text.strip():
            raise ValueError("Text must contain non-whitespace characters.")
        self.text.encode("utf-8")
        if self.goal is not None:
            if not self.goal.strip():
                raise ValueError("Goal must contain non-whitespace characters.")
            self.goal.encode("utf-8")
        if self.granularity in RAG_MODES:
            if self.goal is None or self.max_output_tokens is None:
                raise ValueError("RAG pruning requires a goal and max_output_tokens.")
            for key in self.source_ids or ():
                key.encode("utf-8")
        elif self.source_ids is not None or self.min_sources is not None:
            raise ValueError("Source options require adaptive or selective pruning.")
        if any(not item.start < item.end <= len(self.text) for item in self.protected_ranges):
            raise ValueError("Protected ranges must fit inside the input.")
        return self

    def ranges(self) -> tuple[SourceRange, ...]:
        return tuple(SourceRange(item.start, item.end) for item in self.protected_ranges)

    def policy(self) -> PruningPolicy:
        return PruningPolicy.cleanup(
            mode="task_focused" if self.goal is not None else "preserve_facts",
            thorough=self.thorough,
            granularity=self.granularity,
            min_sources=self.min_sources,
            remove_boilerplate=self.remove_boilerplate,
            remove_contact_details=self.remove_contact_details,
            max_output_tokens=self.max_output_tokens,
            min_keep_probability=self.min_keep_probability,
        )


class ReadyStatus(BaseModel):
    status: Literal["ready"] = "ready"
    backend: Backend
    model: str


class DecisionAudit(BaseModel):
    unit_id: str
    source: SourceRange
    keep: bool
    reason: str
    probabilities: dict[str, float]


class PruneResponse(BaseModel):
    text: str
    status: Status
    reason: str
    backend: Backend
    model: str
    source_map: tuple[SourceMapEntry, ...]
    stats: PruneStats
    warnings: tuple[str, ...]
    coverage: dict[str, Any] | None = None
    budget_pruning: dict[str, Any] | None = None
    decisions: tuple[DecisionAudit, ...] | None = None


class ErrorResponse(BaseModel):
    detail: str


class BoundedJSONRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                raise HTTPException(415, "Send application/json.")
            if (length := request.headers.get("content-length")) is not None:
                try:
                    declared_size = int(length)
                except ValueError:
                    declared_size = -1
                if not 0 <= declared_size <= MAX_REQUEST_BYTES:
                    raise HTTPException(413, "Request body must fit within 1,000,000 bytes.")
            size = 0

            async def receive() -> Message:
                nonlocal size
                message = await request.receive()
                size += len(message.get("body", b""))
                if size > MAX_REQUEST_BYTES:
                    raise HTTPException(413, "Request body exceeds 1,000,000 bytes.")
                return message

            return await handler(Request(request.scope, receive=receive))

        return route


@dataclass(slots=True)
class _Worker:
    model: str
    prune: Callable[[PruneRequest], Awaitable[PruneResult]]
    in_flight: int = 0
    capacity: int = 1

    @contextmanager
    def admit(self) -> Iterator[None]:
        if self.in_flight >= self.capacity:
            raise HTTPException(503, "Pruning is at capacity.", {"Retry-After": "1"})
        self.in_flight += 1
        try:
            yield
        finally:
            self.in_flight -= 1


@dataclass(slots=True)
class _FlashExecutor:
    executor: ThreadPoolExecutor
    runtime: FlashV13Isolated
    telemetry: "ServiceMetrics | None" = None

    async def run[T](self, operation: Callable[[], T], *, measure: bool = True) -> T:
        loop = asyncio.get_running_loop()
        if self.telemetry is not None and measure:
            submitted = time.monotonic()
            self.telemetry.queued.inc()
            try:
                future = loop.run_in_executor(
                    self.executor, self.telemetry.run_queued, operation, submitted
                )
            except BaseException:
                self.telemetry.queued.dec()
                raise
        else:
            future = loop.run_in_executor(self.executor, operation)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # A submitted GPU call retains its admission slot until it has finished.
            with suppress(Exception):
                await asyncio.shield(future)
            raise


@asynccontextmanager
async def _openai_worker(
    limits: ExecutionLimits, telemetry: "ServiceMetrics | None", target: TargetProfile | None
) -> AsyncIterator[_Worker]:
    provider = OpenAIDecisionsProvider.from_env(model="gpt-6-luna")
    passages = OpenAIPassageProvider.from_env(model=provider.model)
    async with (
        AsyncPruner(provider, limits=limits, target=target) as decisions,
        AsyncPruner(passages, limits=limits, target=target) as selection,
    ):

        async def prune(payload: PruneRequest) -> PruneResult:
            with telemetry.processing() if telemetry is not None else nullcontext():
                use_decisions = (
                    payload.thorough
                    or payload.goal is not None
                    or payload.max_output_tokens is not None
                    or payload.granularity not in (None, "sentence")
                )
                pruner = decisions if use_decisions else selection
                return await pruner.prune(
                    payload.text,
                    goal=payload.goal,
                    policy=payload.policy(),
                    protected_ranges=payload.ranges(),
                    source_ids=payload.source_ids,
                )

        yield _Worker(provider.model, prune)


@asynccontextmanager
async def _perplexity_worker(
    limits: ExecutionLimits,
    telemetry: "ServiceMetrics | None",
    target: TargetProfile | None,
    *,
    model: str | None = None,
) -> AsyncIterator[_Worker]:
    provider = (
        PerplexityDecisionsProvider.from_env(model=model)
        if model is not None
        else PerplexityDecisionsProvider.from_env()
    )
    async with AsyncPruner(provider, limits=limits, target=target) as pruner:

        async def prune(payload: PruneRequest) -> PruneResult:
            with telemetry.processing() if telemetry is not None else nullcontext():
                return await pruner.prune(
                    payload.text,
                    goal=payload.goal,
                    policy=payload.policy(),
                    protected_ranges=payload.ranges(),
                    source_ids=payload.source_ids,
                )

        yield _Worker(provider.model, prune)


@asynccontextmanager
async def _flash_worker(
    checkpoint: Path,
    device: str,
    limits: ExecutionLimits,
    guard_batch_tokens: int | None,
    telemetry: "ServiceMetrics | None",
    target: TargetProfile | None,
) -> AsyncIterator[tuple[_Worker, _FlashExecutor]]:
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="lessiswise-flash") as executor:
        runtime = await loop.run_in_executor(
            executor, lambda: FlashV13Isolated.from_checkpoint(checkpoint, device=device)
        )
        flash = _FlashExecutor(executor, runtime, telemetry)
        try:

            def prune_sync(payload: PruneRequest) -> PruneResult:
                provider = FlashV13IsolatedProvider.for_cleanup(
                    runtime,
                    guard_batch_tokens=guard_batch_tokens,
                )
                with Pruner(provider, limits=limits, target=target) as pruner:
                    return pruner.prune(
                        payload.text,
                        goal=payload.goal,
                        policy=payload.policy(),
                        protected_ranges=payload.ranges(),
                        source_ids=payload.source_ids,
                    )

            async def prune(payload: PruneRequest) -> PruneResult:
                return await flash.run(lambda: prune_sync(payload))

            yield _Worker(runtime.model, prune), flash
        finally:
            await loop.run_in_executor(executor, runtime.close)


def _require_bearer(credentials: HTTPAuthorizationCredentials | None, token: str | None) -> None:
    if token and (
        credentials is None or not compare_digest(credentials.credentials.encode(), token.encode())
    ):
        raise HTTPException(
            401, "A valid bearer token is required.", {"WWW-Authenticate": "Bearer"}
        )


def create_app(
    *,
    backend: Backend,
    checkpoint: Path | None = None,
    device: str = "cuda",
    model: str | None = None,
    max_in_flight: int | None = None,
    api_token: str | None = None,
    limits: ExecutionLimits = API_LIMITS,
    target: TargetProfile | None = None,
    demo_port: int | None = None,
    guard_batch_tokens: int | None = 8192,
    metrics: bool = False,
    metrics_token: str | None = None,
) -> FastAPI:
    """Create one pruning service with a backend fixed at process startup."""
    if backend not in ("openai", "perplexity", "flash"):
        raise ConfigurationError("Choose the openai, perplexity, or flash backend.")
    if (backend == "flash") != (checkpoint is not None):
        raise ConfigurationError("--checkpoint is required for Flash and only applies to Flash.")
    if model is not None and backend != "perplexity":
        raise ConfigurationError("--model currently applies only to the perplexity backend.")
    if demo_port is not None and checkpoint is None:
        raise ConfigurationError("The combined browser demo requires the local Flash checkpoint.")
    if max_in_flight is not None and (type(max_in_flight) is not int or max_in_flight < 1):
        raise ConfigurationError("--max-in-flight must be a positive integer.")
    capacity = max_in_flight if max_in_flight is not None else (4 if backend == "flash" else 8)
    telemetry = None
    if metrics:
        try:
            from .metrics import ServiceMetrics
        except ModuleNotFoundError as error:
            if error.name != "prometheus_client":
                raise
            raise ConfigurationError(
                "Install lessiswise[api] to enable Prometheus metrics."
            ) from None
        telemetry = ServiceMetrics(backend)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, Any]]:
        if backend == "perplexity":
            async with _perplexity_worker(limits, telemetry, target, model=model) as worker:
                worker.capacity = capacity
                yield {"worker": worker}
            return
        if checkpoint is None:
            async with _openai_worker(limits, telemetry, target) as worker:
                worker.capacity = capacity
                yield {"worker": worker}
            return
        async with _flash_worker(
            checkpoint, device, limits, guard_batch_tokens, telemetry, target
        ) as (
            worker,
            flash,
        ):
            worker.capacity = capacity
            state: dict[str, Any] = {"worker": worker}
            if demo_port is not None:
                from .web import flash_application

                state["demo"] = await flash.run(
                    lambda: flash_application(
                        flash.runtime,
                        checkpoint,
                        device,
                        guard_batch_tokens,
                        limits,
                        target,
                    ),
                    measure=False,
                )
                state["flash"] = flash
            yield state

    app = FastAPI(title="LessIsWise Pruning API", version=__version__, lifespan=lifespan)
    router = APIRouter(route_class=BoundedJSONRoute)
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": "Invalid pruning request."})

    @app.get("/healthz")
    async def health(request: Request) -> ReadyStatus:
        worker = cast(_Worker, request.state.worker)
        return ReadyStatus(backend=backend, model=worker.model)

    async def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
    ) -> None:
        _require_bearer(credentials, api_token)

    if telemetry is not None:
        exporter = telemetry

        @app.middleware("http")
        async def measure_requests(
            request: Request, call_next: Callable[[Request], Awaitable[Response]]
        ) -> Response:
            if request.method != "POST" or request.url.path != "/v1/prune":
                return await call_next(request)
            started = time.monotonic()
            status: int | None = 500
            try:
                response = await call_next(request)
                status = response.status_code
                return response
            except asyncio.CancelledError:
                status = None
                raise
            finally:
                if status is not None:
                    exporter.finish_http_request(status, time.monotonic() - started)

        @app.get("/metrics", include_in_schema=False)
        def scrape(
            credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
        ) -> Response:
            _require_bearer(credentials, metrics_token or api_token)
            return Response(
                exporter.scrape(),
                headers={"Content-Type": exporter.content_type, "Cache-Control": "no-store"},
            )

    @router.post(
        "/v1/prune",
        response_model_exclude_unset=True,
        dependencies=[Security(authorize)] if api_token else None,
        responses={
            code: {"model": ErrorResponse, "description": description}
            for code, description in {
                401: "A valid bearer token is required when authentication is configured.",
                413: "The request exceeds the byte limit.",
                415: "The request must be JSON.",
                422: "The request does not match the pruning schema.",
                503: "The service is at capacity. Retry later.",
            }.items()
        },
    )
    async def prune(payload: PruneRequest, request: Request) -> PruneResponse:
        worker = cast(_Worker, request.state.worker)
        outcome = "error"
        result = None
        try:
            with worker.admit():
                result = await worker.prune(payload)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except HTTPException as error:
            if error.status_code == 503:
                outcome = "overloaded"
            raise
        except ValidationError:
            outcome = "invalid"
            raise HTTPException(422, "Invalid pruning request.") from None
        else:
            outcome = result.status.value
        finally:
            if telemetry is not None:
                telemetry.finish_request(payload.mode, outcome, result)
        response = PruneResponse(
            text=result.text,
            status=result.status,
            reason=result.reason,
            backend=backend,
            model=worker.model,
            source_map=result.source_map,
            stats=result.stats,
            warnings=result.warnings,
        )
        if "coverage" in result.provenance:
            response.coverage = result.provenance["coverage"]
        if "budget_pruning" in result.provenance:
            response.budget_pruning = result.provenance["budget_pruning"]
        if payload.include_decisions:
            response.decisions = tuple(
                DecisionAudit(
                    unit_id=decision.unit_id,
                    source=decision.source,
                    keep=decision.keep,
                    reason=decision.reason,
                    probabilities=dict(decision.probabilities),
                )
                for decision in result.decisions
            )
        return response

    app.include_router(router)
    if demo_port is not None:
        from .web import install_routes

        install_routes(app, port=demo_port)
    return app


def serve(
    *,
    backend: Backend,
    checkpoint: Path | None,
    device: str,
    host: str,
    port: int,
    max_in_flight: int | None,
    model: str | None = None,
    metrics: bool = False,
    target: TargetProfile | None = None,
) -> None:
    if not 1 <= port <= 65535:
        raise ConfigurationError("Choose an API port between 1 and 65535.")
    api_token = os.getenv("LESSISWISE_API_TOKEN")
    metrics_token = os.getenv("LESSISWISE_METRICS_TOKEN") or api_token
    if metrics and not metrics_token:
        try:
            loopback = ip_address(host).is_loopback
        except ValueError:
            loopback = host.lower() == "localhost"
        if not loopback:
            raise ConfigurationError(
                "Set LESSISWISE_METRICS_TOKEN or LESSISWISE_API_TOKEN to enable metrics "
                "on a non-loopback address."
            )
    app = create_app(
        backend=backend,
        checkpoint=checkpoint,
        device=device,
        model=model,
        max_in_flight=max_in_flight,
        api_token=api_token,
        metrics=metrics,
        metrics_token=metrics_token,
        target=target,
    )
    uvicorn.run(app, host=host, port=port, workers=1)
