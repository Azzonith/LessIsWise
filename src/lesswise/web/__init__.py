"""Small loopback web UI for inspecting actual model-driven pruning."""

import json
import threading
from collections.abc import Callable
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..engine import Pruner
from ..errors import ConfigurationError, LessWiseError, ProviderError, ValidationError
from ..models import ExecutionLimits
from ..policy import PruningPolicy
from ..providers import LlamaCppProvider, local_provider_from_profile

MAX_INPUT_CHARS = 100_000
MAX_BODY_BYTES = 1_000_000
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
type ProviderFactory = Callable[[], LlamaCppProvider]


class WebApplication:
    def __init__(
        self,
        provider_factory: ProviderFactory = LlamaCppProvider,
        *,
        models: dict[str, tuple[str, ProviderFactory]] | None = None,
        default_model: str = "default",
    ) -> None:
        self.provider_factory = provider_factory
        self.models = (
            models
            if models is not None
            else {"default": ("Local model", lambda: self.provider_factory())}
        )
        if default_model not in self.models:
            raise ConfigurationError("The default UI model must be registered.")
        self.default_model = default_model
        self._running = threading.Lock()

    def model_options(self) -> dict[str, Any]:
        return {
            "default": self.default_model,
            "models": [{"id": key, "label": label} for key, (label, _) in self.models.items()],
        }

    def _select(self, model: str | None) -> tuple[str, ProviderFactory]:
        key = self.default_model if model is None else model
        if not isinstance(key, str) or key not in self.models:
            raise ValidationError("Choose a registered local model.")
        return key, self.models[key][1]

    def status(self, model: str | None = None) -> dict[str, Any]:
        key, factory = self._select(model)
        provider = factory()
        supports_fast = provider.capabilities.supports_shared_scoring
        try:
            info = provider.check(timeout=3)
            return {
                "ready": True,
                "model": info["model"],
                "selected": key,
                "supports_fast_passages": supports_fast,
                "supports_block_passages": supports_fast
                and provider.capabilities.supports_choice_readout,
            }
        except LessWiseError:
            return {
                "ready": False,
                "model": provider.model,
                "selected": key,
                "supports_fast_passages": supports_fast,
                "supports_block_passages": supports_fast
                and provider.capabilities.supports_choice_readout,
            }
        finally:
            provider.close()

    def clean(
        self,
        text: str,
        model: str | None = None,
        mode: str = "sentences",
        remove_boilerplate: bool = False,
        remove_contact_details: bool = False,
        passage_threshold: float = 0.7,
        word_threshold: float = 0.9,
        block_first: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValidationError("Paste some text to clean.")
        if len(text) > MAX_INPUT_CHARS:
            raise ValidationError("Please use at most 100,000 characters per run.")
        if mode not in ("words", "sentences", "sentences-fast"):
            raise ValidationError("Choose Words/spans or Sentences.")
        if type(remove_boilerplate) is not bool:
            raise ValidationError("Boilerplate removal must be enabled or disabled.")
        if type(remove_contact_details) is not bool:
            raise ValidationError("Contact removal must be enabled or disabled.")
        if type(block_first) is not bool:
            raise ValidationError("Block grouping must be enabled or disabled.")
        if block_first and mode == "sentences-fast":
            raise ValidationError("Choose Passages or Passages to words for block grouping.")
        for label, value in (("Passage", passage_threshold), ("Word", word_threshold)):
            if type(value) not in (int, float) or not 0.5 <= value <= 1:
                raise ValidationError(f"{label} threshold must be a number from 0.5 to 1.")
        key, factory = self._select(model)
        if not self._running.acquire(blocking=False):
            raise ProviderError("ui_busy", billing_unknown=False)
        try:
            provider = factory()
            fast_passages = mode == "sentences-fast"
            if block_first and not (
                provider.capabilities.supports_shared_scoring
                and provider.capabilities.supports_choice_readout
            ):
                provider.close()
                raise ValidationError("Choose the shared-scoring local model for block grouping.")
            if fast_passages and not provider.capabilities.supports_shared_scoring:
                provider.close()
                raise ValidationError("Choose the shared-scoring local model for faster passages.")
            if fast_passages:
                mode = "sentences"
            policy_factory = (
                PruningPolicy.word_pruning if mode == "words" else PruningPolicy.model_driven
            )
            policy = policy_factory(
                on_provider_error="raise",
                remove_boilerplate=remove_boilerplate,
                remove_contact_details=remove_contact_details,
                shared_scoring=provider.capabilities.supports_shared_scoring,
                passage_strategy="block-first"
                if block_first
                else "keep-veto"
                if fast_passages
                else "guarded",
                delete_threshold=passage_threshold,
            )
            policy = replace(
                policy,
                passage_first=mode == "words",
                word_delete_threshold=word_threshold,
                word_retain_threshold=1 - word_threshold,
            )
            if mode == "words" and not policy.uses_passage_roles:
                policy = replace(
                    policy, delete_threshold=word_threshold, retain_threshold=1 - word_threshold
                )
            with Pruner(
                provider,
                policy=policy,
                limits=ExecutionLimits(
                    max_provider_requests=128, timeout_seconds=60, deadline_seconds=180
                ),
            ) as pruner:
                result = pruner.prune(text)
            report = result.to_dict(include_text=False)
            word_audit = result.provenance.get("word_pruning")
            input_usage = [item.input_tokens for item in result.stats.usage]
            output_usage = [item.output_tokens for item in result.stats.usage]
            evaluations = [item.model_evaluations for item in result.stats.usage]
            slots = [item.decision_slots for item in result.stats.usage]
            return {
                "text": result.text,
                "source_map": report["source_map"],
                "status": result.status,
                "reason": result.reason,
                "stats": report["stats"],
                "model": pruner.provider.model,
                "selected": key,
                "profile": result.provenance["policy"]["profile"],
                "mode": mode,
                "remove_boilerplate": remove_boilerplate,
                "remove_contact_details": remove_contact_details,
                "shared_scoring": provider.capabilities.supports_shared_scoring,
                "passage_strategy": policy.passage_strategy,
                "thresholds": {
                    "passage": passage_threshold,
                    "word": word_threshold,
                    "word_loss": 1 - word_threshold,
                },
                "word_pruning": word_audit,
                "work": {
                    "questions": word_audit["scored_questions"]
                    if word_audit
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
        finally:
            self._running.release()


def application_from_registry(path: Path) -> WebApplication:
    """An explicit local allowlist; HTTP clients can select IDs, never file paths."""
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
        if registry["schema_version"] != 1 or not isinstance(registry["models"], list):
            raise ValueError
        models: dict[str, tuple[str, ProviderFactory]] = {}
        for item in registry["models"]:
            key, label, profile = item["id"], item["label"], item["profile"]
            if (
                not isinstance(key, str)
                or not key
                or key in models
                or not isinstance(label, str)
                or not label
                or not isinstance(profile, str)
            ):
                raise ValueError
            profile_path = (path.parent / profile).resolve()
            # Validate the profile now; construction is offline and loads no weights.
            local_provider_from_profile(profile_path).close()

            def factory(profile_path: Path = profile_path) -> LlamaCppProvider:
                return local_provider_from_profile(profile_path)

            models[key] = (label, factory)
        return WebApplication(models=models, default_model=registry["default"])
    except OSError, ValueError, TypeError, KeyError:
        raise ConfigurationError("Invalid local UI model registry or model profile.") from None


class LocalWebServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], application: WebApplication) -> None:
        self.application = application
        super().__init__(address, RequestHandler)


class RequestHandler(BaseHTTPRequestHandler):
    server: LocalWebServer

    def log_message(self, format: str, *args: Any) -> None:
        # Requests and pasted text are not logged by this UI server.
        pass

    def _trusted(self, *, posting: bool = False) -> bool:
        port = self.server.server_port
        authorities = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "").lower() not in authorities:
            self._json(403, {"error": "Open the UI using its localhost address."})
            return False
        origin = self.headers.get("Origin")
        if posting and origin and origin not in {f"http://{host}" for host in authorities}:
            self._json(403, {"error": "This request must come from the local UI."})
            return False
        return True

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict[str, Any]) -> None:
        self._send(status, json.dumps(data, ensure_ascii=True).encode(), "application/json")

    def do_GET(self) -> None:
        if not self._trusted():
            return
        url = urlsplit(self.path)
        path = url.path
        if path in ASSETS:
            name, content_type = ASSETS[path]
            self._send(200, files(__package__).joinpath(name).read_bytes(), content_type)
        elif path == "/api/models":
            self._json(200, self.server.application.model_options())
        elif path == "/api/status":
            try:
                model = parse_qs(url.query).get("model", [None])[0]
                self._json(200, self.server.application.status(model))
            except ValidationError:
                self._json(400, {"ready": False, "error": "Choose a registered local model."})
            except LessWiseError:
                self._json(503, {"ready": False, "error": "Check the local model configuration."})
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if not self._trusted(posting=True):
            return
        if self.path != "/api/clean":
            self._json(404, {"error": "Not found."})
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self._json(415, {"error": "Send JSON text."})
            return
        try:
            size = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            size = -1
        if not 0 <= size <= MAX_BODY_BYTES:
            self._json(413, {"error": "The input is too large."})
            return
        try:
            self.connection.settimeout(10)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                raise ValidationError("Paste text in the input box.")
            self._json(
                200,
                self.server.application.clean(
                    data["text"],
                    data.get("model"),
                    data.get("mode", "sentences"),
                    data.get("remove_boilerplate", False),
                    data.get("remove_contact_details", False),
                    data.get("passage_threshold", 0.7),
                    data.get("word_threshold", 0.9),
                    data.get("block_first", False),
                ),
            )
        except ConfigurationError:
            self._json(503, {"error": "Check the selected local model configuration."})
        except ValidationError as error:
            self._json(400, {"error": str(error)})
        except ValueError, UnicodeError:
            self._json(400, {"error": "Send JSON with nonempty text, up to 100,000 characters."})
        except ProviderError as error:
            if error.code == "ui_busy":
                self._json(409, {"error": "Another clean operation is running. Try again shortly."})
            else:
                self._json(
                    502,
                    {
                        "error": "The local model request failed. Check that llama.cpp is running.",
                        "code": error.code,
                    },
                )
        except LessWiseError:
            self._json(502, {"error": "The model returned unusable scores. Your input is intact."})
        except OSError:
            # The browser may have closed while inference was running.
            pass
        except Exception:
            self._json(500, {"error": "Cleaning failed. Your input is intact."})


def serve(
    *, port: int = 8088, profile_path: Path | None = None, models_path: Path | None = None
) -> None:
    if not 1 <= port <= 65535:
        raise ConfigurationError("Choose a web port between 1 and 65535.")
    factory = (
        (lambda: LlamaCppProvider.from_profile(profile_path))
        if profile_path is not None
        else LlamaCppProvider
    )
    if profile_path is not None and models_path is not None:
        raise ConfigurationError("Choose a single model profile or a UI model registry.")
    application = application_from_registry(models_path) if models_path else WebApplication(factory)
    with LocalWebServer(("127.0.0.1", port), application) as server:
        print(f"LessWise: http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
