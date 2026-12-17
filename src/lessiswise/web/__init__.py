"""Small loopback web UI for inspecting actual model-driven pruning."""

import os
import threading
from collections.abc import Awaitable, Callable
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from ..accounting import TargetProfile
from ..api import API_LIMITS, MAX_REQUEST_BYTES, MAX_TEXT_CHARS, BoundedJSONRoute
from ..engine import Pruner
from ..errors import ConfigurationError, LessIsWiseError, ProviderError, ValidationError
from ..models import ExecutionLimits, PruneResult, Status
from ..policy import RAG_MODES, Granularity, PassageStrategy, PruningPolicy
from ..providers import (
    OpenAIDecisionsProvider,
    OpenAIPassageProvider,
    PerplexityDecisionsProvider,
)
from ..providers.base import DecisionProvider
from ..providers.flash import FlashV13Isolated, FlashV13IsolatedProvider

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
OPENAI_LABEL = "OpenAI · gpt-6-luna"
PERPLEXITY_LABEL = "Perplexity · pplx-decider-flash-latest"


class WebProvider(DecisionProvider, Protocol):
    def check(self, *, timeout: float) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class TimingProvider(Protocol):
    def enable_timings(self) -> None: ...

    def timings(self) -> list[dict[str, Any]]: ...


@runtime_checkable
class GuardBatchProvider(Protocol):
    def set_guard_batch_tokens(self, tokens: int) -> None: ...


type ProviderFactory = Callable[[], WebProvider]


def _openai_provider() -> OpenAIDecisionsProvider:
    return OpenAIDecisionsProvider(api_key=os.getenv("OPENAI_API_KEY"))


def _perplexity_provider() -> PerplexityDecisionsProvider:
    return PerplexityDecisionsProvider(api_key=os.getenv("PERPLEXITY_API_KEY"))


_REMOTE_FACTORIES = (_openai_provider, _perplexity_provider)


def _context_limit(provider: WebProvider) -> int:
    caps = provider.capabilities
    return min(caps.max_context_tokens, caps.max_request_tokens)


def _limit_notices(
    result: PruneResult, policy: PruningPolicy, provider: WebProvider, limits: ExecutionLimits
) -> list[dict[str, str | int]]:
    maxima = {
        "passage_candidate_limit": policy.max_passage_candidates,
        "context_limit": _context_limit(provider),
        "request_budget": limits.max_provider_requests,
    }
    audit = result.provenance.get("passage_pruning") or {}
    stages = (
        (("passages", result.reason),)
        if result.status == Status.SKIPPED
        else (
            ("block_refinement", (audit.get("block_pruning") or {}).get("refinement_skip_reason")),
        )
    )
    return [
        {"stage": stage, "reason": reason, "maximum": maxima[reason]}
        for stage, reason in stages
        if reason in maxima
    ]


_DEFAULT_THRESHOLD = object()


class WebApplication:
    def __init__(
        self,
        provider_factory: ProviderFactory | None = None,
        *,
        models: dict[str, tuple[str, ProviderFactory]] | None = None,
        default_model: str = "default",
        limits: ExecutionLimits = API_LIMITS,
        shared_scoring: bool = True,
        target: TargetProfile | None = None,
    ) -> None:
        self.provider_factory = provider_factory or _openai_provider
        if models is None and provider_factory is None:
            models = {"openai": (OPENAI_LABEL, self.provider_factory)}
            default_model = "openai"
        self.models = (
            models
            if models is not None
            else {"default": ("Local model", lambda: self.provider_factory())}
        )
        if default_model not in self.models:
            raise ConfigurationError("The default UI model must be registered.")
        self.default_model = default_model
        self.limits = limits
        self.shared_scoring = shared_scoring
        self.target = target
        self._running = threading.Lock()

    def add_openai(self, *, default: bool = False) -> None:
        key = "openai"
        if key in self.models:
            raise ConfigurationError("The UI registry ID 'openai' is already in use.")
        self.models[key] = (OPENAI_LABEL, _openai_provider)
        if default:
            self.default_model = key

    def add_perplexity(self, *, default: bool = False) -> None:
        key = "perplexity"
        if key in self.models:
            raise ConfigurationError("The UI registry ID 'perplexity' is already in use.")
        self.models[key] = (PERPLEXITY_LABEL, _perplexity_provider)
        if default:
            self.default_model = key

    def model_options(self) -> dict[str, Any]:
        return {
            "default": self.default_model,
            "models": [
                {
                    "id": key,
                    "label": label,
                    **({"remote": True} if factory in _REMOTE_FACTORIES else {}),
                }
                for key, (label, factory) in self.models.items()
            ],
        }

    def _select(self, model: str | None) -> tuple[str, ProviderFactory]:
        key = self.default_model if model is None else model
        if not isinstance(key, str) or key not in self.models:
            raise ValidationError("Choose a registered model.")
        return key, self.models[key][1]

    def status(self, model: str | None = None) -> dict[str, Any]:
        key, factory = self._select(model)
        provider = factory()
        supports_fast = self.shared_scoring and provider.capabilities.supports_shared_scoring
        result: dict[str, Any] = {
            "ready": False,
            "model": provider.model,
            "selected": key,
            "budget_counter": self.target.counter.basis if self.target else None,
            "exact_counter": bool(self.target and self.target.counter.exact),
            "supports_fast_passages": supports_fast,
            "supports_block_passages": supports_fast
            and provider.capabilities.supports_choice_readout,
            "limits": {
                "input_characters": MAX_TEXT_CHARS,
                "request_bytes": MAX_REQUEST_BYTES,
                "context_tokens": _context_limit(provider),
            },
        }
        try:
            info = provider.check(timeout=3)
            result.update(ready=True, model=info["model"])
            if "runtime" in info:
                result["runtime"] = info["runtime"]
        except ConfigurationError as error:
            if factory in _REMOTE_FACTORIES:
                result["error"] = str(error)
        except LessIsWiseError:
            pass
        finally:
            provider.close()
        return result

    def clean(
        self,
        text: str,
        model: str | None = None,
        mode: str = "sentences",
        remove_boilerplate: bool = False,
        remove_contact_details: bool = False,
        passage_threshold: Any = _DEFAULT_THRESHOLD,
        block_first: bool = False,
        include_timings: bool = False,
        guard_batch_tokens: int | None = None,
        thorough: bool = False,
        goal: str | None = None,
        max_output_tokens: int | None = None,
        min_keep_probability: float = 1.0,
        granularity: Granularity | None = None,
        min_sources: int | None = None,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValidationError("Paste some text to clean.")
        if len(text) > MAX_TEXT_CHARS:
            raise ValidationError(
                f"The input exceeds the editor limit of {MAX_TEXT_CHARS:,} characters. "
                "Use a shorter section."
            )
        text.encode("utf-8")
        if mode not in ("sentences", "sentences-fast"):
            raise ValidationError("Choose Passages mode.")
        if type(remove_boilerplate) is not bool:
            raise ValidationError("Boilerplate removal must be enabled or disabled.")
        if type(remove_contact_details) is not bool:
            raise ValidationError("Contact removal must be enabled or disabled.")
        if type(thorough) is not bool:
            raise ValidationError("Thorough checks must be enabled or disabled.")
        if type(block_first) is not bool:
            raise ValidationError("Block grouping must be enabled or disabled.")
        if type(include_timings) is not bool:
            raise ValidationError("Timing diagnostics must be enabled or disabled.")
        if guard_batch_tokens is not None and (
            type(guard_batch_tokens) is not int
            or guard_batch_tokens < 1
            or mode != "sentences"
            or block_first
        ):
            raise ValidationError(
                "A guard batch limit needs a positive integer in guarded Passages."
            )
        if block_first and mode == "sentences-fast":
            raise ValidationError("Choose Passages for block grouping.")
        if goal is not None and (not isinstance(goal, str) or not goal.strip()):
            raise ValidationError("Goal must be a non-empty string when supplied.")
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens < 1
        ):
            raise ValidationError("max_output_tokens must be a positive integer.")
        if type(min_keep_probability) not in (int, float) or not 0 <= min_keep_probability <= 1:
            raise ValidationError("min_keep_probability must be a number from 0 to 1.")
        if granularity is not None and granularity not in (
            "sentence",
            "paragraph",
            "two_stage",
            *RAG_MODES,
        ):
            raise ValidationError("Unknown pruning granularity.")
        legacy_strategy = (
            block_first
            or mode == "sentences-fast"
            or guard_batch_tokens is not None
            or not self.shared_scoring
        )
        if granularity in RAG_MODES:
            if goal is None or max_output_tokens is None or legacy_strategy:
                raise ValidationError(
                    "RAG pruning requires a goal, token target and inline scoring."
                )
            if min_sources is not None and (type(min_sources) is not int or min_sources < 0):
                raise ValidationError("min_sources must be a nonnegative integer.")
        elif min_sources is not None or source_ids is not None:
            raise ValidationError("Source options require adaptive or selective pruning.")
        effective_passage_threshold = (
            (0.7 if legacy_strategy else 0.55)
            if passage_threshold is _DEFAULT_THRESHOLD
            else passage_threshold
        )
        if (
            type(effective_passage_threshold) not in (int, float)
            or not 0.5 <= effective_passage_threshold <= 1
        ):
            raise ValidationError("Passage threshold must be a number from 0.5 to 1.")
        key, factory = self._select(model)
        if not self._running.acquire(blocking=False):
            raise ProviderError("ui_busy", billing_unknown=False)
        try:
            if (
                factory is _openai_provider
                and self.shared_scoring
                and mode == "sentences"
                and goal is None
                and max_output_tokens is None
                and granularity in (None, "sentence")
                and not (thorough or block_first or guard_batch_tokens is not None)
                and effective_passage_threshold in (0.55, 0.7)
            ):
                provider: WebProvider = OpenAIPassageProvider(api_key=os.getenv("OPENAI_API_KEY"))
            else:
                provider = factory()
            fast_passages = mode == "sentences-fast"
            if block_first and not (
                self.shared_scoring
                and provider.capabilities.supports_shared_scoring
                and provider.capabilities.supports_choice_readout
            ):
                provider.close()
                raise ValidationError("Choose the shared-scoring local model for block grouping.")
            if fast_passages and not (
                self.shared_scoring and provider.capabilities.supports_shared_scoring
            ):
                provider.close()
                raise ValidationError("Keep-veto requires a shared-scoring local model.")
            if guard_batch_tokens is not None:
                if (
                    not isinstance(provider, GuardBatchProvider)
                    or not self.shared_scoring
                    or not provider.capabilities.supports_shared_scoring
                    or guard_batch_tokens > provider.capabilities.max_request_tokens
                ):
                    provider.close()
                    raise ValidationError("The selected model cannot use that guard batch limit.")
                provider.set_guard_batch_tokens(guard_batch_tokens)
            timing_provider = None
            if include_timings:
                if not isinstance(provider, TimingProvider):
                    provider.close()
                    raise ValidationError("The selected model does not expose timing diagnostics.")
                timing_provider = provider
                timing_provider.enable_timings()
            if fast_passages:
                mode = "sentences"
            strategy_override: PassageStrategy | None = (
                "block-first"
                if block_first
                else "keep-veto"
                if fast_passages
                else "guarded"
                if guard_batch_tokens is not None
                else "single-pass"
                if isinstance(provider, OpenAIPassageProvider)
                and effective_passage_threshold == 0.7
                else None
            )
            policy = PruningPolicy.cleanup(
                mode="task_focused" if goal is not None else "preserve_facts",
                thorough=thorough or guard_batch_tokens is not None,
                granularity=granularity,
                min_sources=min_sources,
                on_provider_error="raise",
                remove_boilerplate=remove_boilerplate,
                remove_contact_details=remove_contact_details,
                shared_scoring=self.shared_scoring,
                passage_strategy=strategy_override,
                passage_threshold=effective_passage_threshold,
                max_output_tokens=max_output_tokens,
                min_keep_probability=min_keep_probability,
            )
            with Pruner(provider, policy=policy, limits=self.limits, target=self.target) as pruner:
                result = pruner.prune(text, goal=goal, source_ids=source_ids)
            report = result.to_dict(include_text=False)
            passage_audit = result.provenance.get("passage_pruning")
            input_usage = [item.input_tokens for item in result.stats.usage]
            output_usage = [item.output_tokens for item in result.stats.usage]
            evaluations = [item.model_evaluations for item in result.stats.usage]
            slots = [item.decision_slots for item in result.stats.usage]
            response = {
                "text": result.text,
                "source_map": report["source_map"],
                "status": result.status,
                "reason": result.reason,
                "limit_notices": _limit_notices(result, policy, provider, self.limits),
                "stats": report["stats"],
                "model": pruner.provider.model,
                "selected": key,
                "profile": result.provenance["policy"]["profile"],
                "prompt_version": result.provenance["prompt_version"],
                "segmenter_version": result.provenance["segmenter_version"],
                "mode": mode,
                "remove_boilerplate": remove_boilerplate,
                "remove_contact_details": remove_contact_details,
                "shared_scoring": policy.shared_scoring,
                "passage_strategy": policy.passage_strategy,
                "granularity": policy.granularity,
                "thresholds": {
                    "passage": effective_passage_threshold,
                },
                "passage_pruning": passage_audit,
                "work": {
                    "questions": passage_audit["scored_questions"]
                    if passage_audit
                    else sum(len(d.probabilities) for d in result.decisions),
                    "requests": result.stats.attempts,
                    "model_evaluations": sum(v for v in evaluations if v is not None)
                    if evaluations and all(v is not None for v in evaluations)
                    else None,
                    "decision_slots": sum(v for v in slots if v is not None)
                    if slots and all(v is not None for v in slots)
                    else None,
                    "model_prompts": sum(v for v in output_usage if v is not None)
                    if output_usage and all(v is not None for v in output_usage)
                    else None,
                    "model_input_tokens": sum(v for v in input_usage if v is not None)
                    if input_usage and all(v is not None for v in input_usage)
                    else None,
                },
                "decisions": [
                    {
                        "passage": text[d.source.start : d.source.end],
                        "start": d.source.start,
                        "end": d.source.end,
                        "keep": d.keep,
                        "reason": d.reason,
                        "scores": {
                            "keep": dict(d.probabilities).get("keep"),
                            "removable": dict(d.probabilities).get("filler"),
                            "information": dict(d.probabilities).get("information"),
                            "context_required": dict(d.probabilities).get("context_required"),
                            "author_request": dict(d.probabilities).get("author_intent"),
                            "keep_probability": dict(d.probabilities).get("keep_probability"),
                            "keep_confirmation": dict(d.probabilities).get("keep_confirmation"),
                        },
                    }
                    for d in result.decisions
                ],
            }
            if "coverage" in result.provenance:
                response["coverage"] = result.provenance["coverage"]
            if "budget_pruning" in result.provenance:
                response["budget_pruning"] = result.provenance["budget_pruning"]
            if timing_provider is not None:
                response["timings"] = timing_provider.timings()
            if guard_batch_tokens is not None:
                response["guard_batch_tokens"] = guard_batch_tokens
            return response
        finally:
            self._running.release()


def flash_application(
    runtime: FlashV13Isolated,
    checkpoint: Path,
    device: str,
    guard_batch_tokens: int | None,
    limits: ExecutionLimits,
    target: TargetProfile | None = None,
) -> WebApplication:
    torch = import_module("torch")
    runtime_info = {
        "backend": "pplx-isolated-fused",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_properties(device).name,
        "context_tokens": runtime.decider.max_length,
        "guard_batch_tokens": guard_batch_tokens,
        "checkpoint_index_sha256": sha256(
            (checkpoint / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
    }

    class WebFlashProvider(FlashV13IsolatedProvider):
        def check(self, *, timeout: float) -> dict[str, Any]:
            return {"model": self.model, "runtime": runtime_info}

    application = WebApplication(
        models={
            "flash-v1.3": (
                "Perplexity Flash v1.3 · BF16 isolated",
                lambda: WebFlashProvider.for_cleanup(
                    runtime,
                    guard_batch_tokens=guard_batch_tokens,
                ),
            ),
        },
        default_model="flash-v1.3",
        limits=limits,
        target=target,
    )
    application.add_perplexity()
    application.add_openai()
    return application


def install_routes(app: FastAPI, *, port: int, application: WebApplication | None = None) -> None:
    """Attach the loopback experiment UI and its existing benchmark routes."""
    authorities = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{host}" for host in authorities}
    router = APIRouter(route_class=BoundedJSONRoute, include_in_schema=False)

    def demo(request: Request) -> WebApplication:
        return application if application is not None else cast(WebApplication, request.state.demo)

    @app.middleware("http")
    async def guard_ui(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.headers.get("host", "").lower() not in authorities:
            return JSONResponse({"error": "Open the UI using its localhost address."}, 403)
        if request.method == "POST" and (origin := request.headers.get("origin")):
            if origin not in origins:
                return JSONResponse({"error": "This request must come from the local UI."}, 403)
        response = await call_next(request)
        if request.url.path in ASSETS or request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
            )
        return response

    @app.get("/", include_in_schema=False)
    @app.get("/app.js", include_in_schema=False)
    @app.get("/style.css", include_in_schema=False)
    def asset(request: Request) -> Response:
        name, content_type = ASSETS[request.url.path]
        return Response(files(__package__).joinpath(name).read_bytes(), media_type=content_type)

    @app.get("/api/models", include_in_schema=False)
    def models(request: Request) -> dict[str, Any]:
        return demo(request).model_options()

    @app.get("/api/status", include_in_schema=False)
    def status(request: Request, model: str | None = None) -> JSONResponse:
        try:
            return JSONResponse(demo(request).status(model))
        except ValidationError as error:
            return JSONResponse({"ready": False, "error": str(error)}, 400)
        except LessIsWiseError:
            return JSONResponse({"ready": False, "error": "Check the model configuration."}, 503)

    @router.post("/api/clean")
    async def clean(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ValidationError("Paste text in the input box.")
            controller = demo(request)
            operation = partial(
                controller.clean,
                payload["text"],
                payload.get("model"),
                payload.get("mode", "sentences"),
                payload.get("remove_boilerplate", False),
                payload.get("remove_contact_details", False),
                payload.get("passage_threshold", _DEFAULT_THRESHOLD),
                payload.get("block_first", False),
                payload.get("include_timings", False),
                payload.get("guard_batch_tokens"),
                thorough=payload.get("thorough", False),
                goal=payload.get("goal"),
                max_output_tokens=payload.get("max_output_tokens"),
                min_keep_probability=payload.get("min_keep_probability", 1.0),
                granularity=payload.get("granularity"),
                min_sources=payload.get("min_sources"),
                source_ids=payload.get("source_ids"),
            )
            flash = getattr(request.state, "flash", None)
            if flash is not None and payload.get("model") in (None, "flash-v1.3"):
                with request.state.worker.admit():
                    result = await flash.run(operation)
            else:
                result = await run_in_threadpool(operation)
            return JSONResponse(result)
        except HTTPException as error:
            return JSONResponse({"error": error.detail}, error.status_code, headers=error.headers)
        except ConfigurationError:
            return JSONResponse({"error": "Check the selected model configuration."}, 503)
        except ValidationError as error:
            return JSONResponse({"error": str(error)}, 400)
        except (ValueError, UnicodeError):
            return JSONResponse(
                {"error": "Send JSON with nonempty text, up to 100,000 characters."}, 400
            )
        except ProviderError as error:
            if error.code == "ui_busy":
                return JSONResponse(
                    {"error": "Another clean operation is running. Try again shortly."}, 409
                )
            message = {
                "deadline": "Cleaning exceeded the time limit. Try a shorter section.",
                "request_budget": "Cleaning exceeded the model check limit. Try a shorter section.",
                "http_401": "The model rejected the credentials. Check the API key.",
                "http_403": "The model denied access. Check the API key and model access.",
            }.get(error.code, "The model request failed. Check the selected model.")
            return JSONResponse({"error": message, "code": error.code}, 502)
        except LessIsWiseError:
            return JSONResponse(
                {"error": "The model returned unusable scores. Your input is intact."}, 502
            )

    app.include_router(router)


def create_demo_app(application: WebApplication, *, port: int) -> FastAPI:
    app = FastAPI(title="LessIsWise Experiments", docs_url=None, redoc_url=None, openapi_url=None)
    install_routes(app, port=port, application=application)
    return app


def serve(*, port: int = 8088, target: TargetProfile | None = None) -> None:
    if not 1 <= port <= 65535:
        raise ConfigurationError("Choose a web port between 1 and 65535.")
    uvicorn.run(
        create_demo_app(WebApplication(target=target), port=port),
        host="127.0.0.1",
        port=port,
        access_log=False,
    )
