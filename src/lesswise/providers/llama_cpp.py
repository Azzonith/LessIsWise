"""Local Decider inference using llama.cpp's native completion log-probabilities."""

import asyncio
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self
from urllib.parse import urlsplit

from ..errors import ConfigurationError, ProviderError, ResponseError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    PriceSchedule,
    ProviderCapabilities,
    ProviderUsage,
)
from ..social import social_candidate, social_profile
from .remote import RemoteProvider, _unique_object

if TYPE_CHECKING:
    import httpx


class _MissingLabelScores(ResponseError):
    """Valid completion whose top-N list omits a required decision label."""


class LlamaCppProvider(RemoteProvider):
    """Decider plain-layout checkpoints served by a loopback llama-server.

    Binary scores use exact A=no and B=yes logits. Categorical questions use
    one shared prompt and exact option-letter logits with a separate readout
    temperature. Generated text is never interpreted.
    Model loading and process lifetime remain the caller's responsibility.
    """

    name = "local"
    dependency_extra = "local"
    default_url = "http://127.0.0.1:8087"
    environment_key = "LESSWISE_LOCAL_API_KEY"

    def __init__(
        self,
        *,
        model: str = "lesswise-decider-0.8b",
        base_url: str = default_url,
        api_key: str | None = None,
        context_size: int = 32_768,
        temperature: float = 1.03,
        choice_temperature: float | None = None,
        top_logprobs: int = 64,
        max_questions: int = 16,
        prompt_format: str = "decider-plain-v1",
        pricing: PriceSchedule | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ConfigurationError("A local model alias must be specified.")
        if prompt_format != "decider-plain-v1":
            raise ConfigurationError("Unsupported local prompt format.")
        self.prompt_format = prompt_format
        try:
            parsed = urlsplit(base_url)
            _ = parsed.port
        except ValueError, TypeError:
            raise ConfigurationError("Invalid local server URL.") from None
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ConfigurationError("Local base_url must be a loopback server origin.")
        if (
            type(context_size) is not int
            or context_size < 512
            or type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature <= 0
            or type(top_logprobs) is not int
            or not 2 <= top_logprobs <= 512
            or type(max_questions) is not int
            or not 1 <= max_questions <= 64
        ):
            raise ConfigurationError("Invalid local context, temperature, or batch settings.")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("Local api_key must be nonempty when supplied.")
        self.base_url = base_url.rstrip("/")
        super().__init__(
            model=model,
            api_key=api_key,
            url=self.base_url + "/completion",
            pricing=pricing,
            client=client,
            async_client=async_client,
        )
        self.temperature = float(temperature)
        self.choice_temperature = (
            self.temperature if choice_temperature is None else choice_temperature
        )
        if (
            type(self.choice_temperature) not in (int, float)
            or not math.isfinite(self.choice_temperature)
            or self.choice_temperature <= 0
        ):
            raise ConfigurationError("Invalid categorical readout temperature.")
        self.top_logprobs = top_logprobs
        # A batch contains separate prompts; each repeats the full state.
        self.capabilities = ProviderCapabilities(
            64_000, context_size - 1, max_questions, supports_choice_readout=True
        )

    @classmethod
    def from_profile(cls, path: str | Path, **kwargs: Any) -> Self:
        """Read an explicit local setup profile, without network or environment access."""
        try:
            profile = json.loads(Path(path).read_text(encoding="utf-8"))
            if profile["schema_version"] != 1:
                raise ValueError
            server, model = profile["server"], profile["model"]
            if model.get("prompt_format") != "decider-plain-v1":
                raise ValueError
            host, port = server["host"], server["port"]
            if not isinstance(host, str) or type(port) is not int or not 1 <= port <= 65535:
                raise ValueError
            authority = f"[{host}]" if ":" in host else host
            options = {
                "model": server["alias"],
                "base_url": f"http://{authority}:{port}",
                "api_key": server.get("api_key"),
                "context_size": server["context_size"],
                "temperature": model["readout_temperature"],
                "choice_temperature": model.get(
                    "choice_readout_temperature", model["readout_temperature"]
                ),
                "prompt_format": model["prompt_format"],
            }
            return cls(**(options | kwargs))
        except OSError, ValueError, TypeError, KeyError, AttributeError:
            raise ConfigurationError("Invalid local model profile.") from None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _json(body: bytes) -> Any:
        try:
            return json.loads(body, object_pairs_hook=_unique_object)
        except ValueError, TypeError:
            raise ResponseError("Malformed llama.cpp JSON response.") from None

    def _check_props(self, body: bytes) -> dict[str, Any]:
        data = self._json(body)
        if not isinstance(data, dict):
            raise ResponseError("Invalid llama.cpp server properties.")
        settings = data.get("default_generation_settings")
        context = settings.get("n_ctx") if isinstance(settings, dict) else None
        if data.get("model_alias") != self.model:
            raise ProviderError("local_model_mismatch", billing_unknown=False)
        if type(context) is not int or context <= self.capabilities.max_context_tokens:
            raise ProviderError("local_context_mismatch", billing_unknown=False)
        return {"model": self.model, "context_size": context, "backend": "llama.cpp"}

    def check(self, *, timeout: float = 5, max_response_bytes: int = 100_000) -> dict[str, Any]:
        """Explicit readiness, model-alias, and configured-context check."""
        body, _ = self._request("GET", self.base_url + "/props", None, timeout, max_response_bytes)
        return self._check_props(body)

    async def acheck(
        self, *, timeout: float = 5, max_response_bytes: int = 100_000
    ) -> dict[str, Any]:
        body, _ = await self._arequest(
            "GET", self.base_url + "/props", None, timeout, max_response_bytes
        )
        return self._check_props(body)

    def validate_policy_profile(self, profile: str) -> None:
        if profile in ("model-v1", "word-v1"):
            return
        recipe = social_profile()
        if (
            profile != recipe["id"]
            or self.model != recipe["model"]
            or self.temperature != recipe["temperature"]
            or self.prompt_format != "decider-plain-v1"
        ):
            raise ConfigurationError(
                "This social profile requires the installed Decider 0.8B model at temperature 1.03."
            )

    def _prompts(self, request: DecisionRequest) -> list[str]:
        contexts = [request.state] * len(request.questions)
        instructions = [q.instructions for q in request.questions]
        try:
            state = json.loads(request.state, object_pairs_hook=_unique_object)
        except ValueError:
            state = None
        if (
            isinstance(state, dict)
            and state.get("schema_version") == 1
            and isinstance(state.get("policy"), dict)
            and state["policy"].get("profile") == "word-v1"
        ):
            original, edits = state.get("original"), state.get("edits")
            if not isinstance(original, str) or not isinstance(edits, list):
                raise ConfigurationError("Word pruning requires an original and proposed edits.")
            indexed_edits = {}
            for edit in edits:
                if (
                    not isinstance(edit, dict)
                    or not isinstance(edit.get("id"), str)
                    or not isinstance(edit.get("after"), str)
                    or not isinstance(edit.get("selected"), str)
                    or edit["id"] in indexed_edits
                ):
                    raise ConfigurationError("Invalid proposed word edit.")
                indexed_edits[edit["id"]] = edit
            contexts = []
            instructions = []
            for question in request.questions:
                if question.unit_id not in indexed_edits or question.kind not in (
                    "filler",
                    "information",
                ):
                    raise ConfigurationError("Word question does not match a proposed edit.")
                edit = indexed_edits[question.unit_id]
                context = (
                    f"Original text:\n{original}\n\nEdited text:\n{edit['after']}\n\n"
                    f"Selected deletion:\n{edit['selected']}"
                )
                if edit.get("assessment") == "passage_role":
                    context = f"Document:\n{original}\n\nSelected passage:\n{edit['selected']}"
                elif edit.get("assessment") == "passage_role_edit":
                    context = (
                        f"Original message:\n{original}\n\n"
                        f"Message after removing selected passage:\n{edit['after']}\n\n"
                        f"Selected passage:\n{edit['selected']}"
                    )
                elif edit.get("assessment") == "document_review":
                    context = f"Original message:\n{original}\n\nEdited message:\n{edit['after']}"
                if state.get("goal") is not None:
                    context += f"\n\nUser context:\n{state['goal']}"
                contexts.append(context)
                instructions.append(
                    question.instructions.removeprefix(
                        f"For the proposed edit with id {question.unit_id}, "
                    )
                )
        if (
            isinstance(state, dict)
            and state.get("schema_version") == 1
            and isinstance(state.get("policy"), dict)
            and state["policy"].get("profile") in ("decider-social-v1", "model-v1")
        ):
            self.validate_policy_profile(state["policy"]["profile"])
            if state["policy"].get("mode") != "preserve_facts" or (
                state["policy"]["profile"] == "decider-social-v1"
                and state["policy"].get("preserve_tone") is not False
            ):
                raise ConfigurationError("Invalid local profile retention policy.")
            units = state.get("units")
            if not isinstance(units, list):
                raise ConfigurationError("Local profile requires an indexed document.")
            indexed: dict[str, dict[str, Any]] = {}
            for unit in units:
                if (
                    not isinstance(unit, dict)
                    or not isinstance(unit.get("id"), str)
                    or not isinstance(unit.get("text"), str)
                    or unit["id"] in indexed
                ):
                    raise ConfigurationError("Invalid local profile source index.")
                indexed[unit["id"]] = unit
            model_driven = state["policy"]["profile"] == "model-v1"
            recipe = {} if model_driven else social_profile()
            document = state.get("document")
            if model_driven and not isinstance(document, str):
                raise ConfigurationError("Model-driven profile requires the original document.")
            contexts = []
            for question in request.questions:
                unit = indexed.get(question.unit_id)
                if (
                    unit is None
                    or unit.get("eligible") is not True
                    or (not model_driven and not social_candidate(unit["text"]))
                    or question.kind not in ("filler", "information")
                    or (
                        not model_driven
                        and question.instructions != recipe[f"{question.kind}_question"]
                    )
                ):
                    raise ConfigurationError(
                        "Local question does not match its profile or eligible source."
                    )
                contexts.append(
                    f"Document:\n{document}\n\nSelected passage:\n{unit['text']}"
                    if model_driven
                    else unit["text"]
                )
        prompts = []
        for context, instruction, question in zip(
            contexts, instructions, request.questions, strict=True
        ):
            options = question.options or ("no", "yes")
            labels = "\n".join(f"({chr(65 + i)}) {value}" for i, value in enumerate(options))
            prompts.append(
                f"Context:\n{context}\n\nQuestion: {instruction}\nOptions:\n{labels}\nAnswer: ("
            )
        return prompts

    def payload(self, request: DecisionRequest) -> dict[str, Any]:
        if not 1 <= len(request.questions) <= self.capabilities.max_questions:
            raise ConfigurationError("Local request exceeds the configured question batch size.")
        return {
            "model": self.model,
            "prompt": list(dict.fromkeys(self._prompts(request))),
            "n_predict": 1,
            "n_probs": self.top_logprobs,
            "post_sampling_probs": False,
            "temperature": 0,
            "samplers": ["temperature"],
            "stream": False,
            "cache_prompt": False,
            "response_fields": [
                "index",
                "model",
                "truncated",
                "tokens_evaluated",
                "tokens_predicted",
                "completion_probabilities",
            ],
        }

    def estimate_request_tokens(self, request: DecisionRequest) -> int:
        # Unlike a shared-state decision API, every native prompt repeats state.
        # Keep the existing heuristic explicit, accounting for each repetition.
        return sum(
            math.ceil(len(prompt.encode("utf-8", errors="surrogatepass")) / 2)
            + self.capabilities.framing_tokens
            for prompt in self.payload(request)["prompt"]
        )

    def _parse_batch(
        self, body: bytes, request: DecisionRequest, request_id: str | None
    ) -> DecisionResponse:
        prompts = self._prompts(request)
        prompt_indexes = {prompt: i for i, prompt in enumerate(dict.fromkeys(prompts))}
        rows = self._json(body)
        # llama-server unwraps a batch of one into a single completion object.
        if isinstance(rows, dict) and len(prompt_indexes) == 1:
            rows = [rows]
        if not isinstance(rows, list) or len(rows) != len(prompt_indexes):
            raise ResponseError("Local completion batch does not match requested questions.")
        indexed: dict[int, dict[str, Any]] = {}
        input_tokens = output_tokens = 0
        for row in rows:
            if not isinstance(row, dict):
                raise ResponseError("Invalid local completion record.")
            index = row.get("index")
            if (
                type(index) is not int
                or not 0 <= index < len(rows)
                or index in indexed
                or row.get("model") != self.model
                or row.get("truncated") is not False
            ):
                raise ResponseError("Local completion index, model, or context is invalid.")
            consumed, generated = row.get("tokens_evaluated"), row.get("tokens_predicted")
            if (
                type(consumed) is not int
                or consumed < 0
                or type(generated) is not int
                or generated != 1
            ):
                raise ResponseError("Invalid local token usage.")
            input_tokens += consumed
            output_tokens += generated
            indexed[index] = row
        usage = ProviderUsage(input_tokens, output_tokens, request_id=request_id)
        try:
            answers = {}
            for question, prompt in zip(request.questions, prompts, strict=True):
                row = indexed[prompt_indexes[prompt]]
                if question.options:
                    probabilities = self._label_probabilities(
                        row,
                        tuple(chr(65 + i) for i in range(len(question.options))),
                        self.choice_temperature,
                    )
                    assert question.option_index is not None
                    answers[question.name] = probabilities[chr(65 + question.option_index)]
                else:
                    answers[question.name] = self._yes_probability(row)
        except ResponseError as error:
            error.usage = usage
            raise
        return DecisionResponse(answers, self.model, usage)

    def _yes_probability(self, row: dict[str, Any]) -> float:
        return self._label_probabilities(row, ("A", "B"), self.temperature)["B"]

    def _label_probabilities(
        self, row: dict[str, Any], expected: tuple[str, ...], temperature: float
    ) -> dict[str, float]:
        slots = row.get("completion_probabilities")
        if not isinstance(slots, list) or len(slots) != 1 or not isinstance(slots[0], dict):
            raise ResponseError("Expected one local token probability record.")
        candidates = slots[0].get("top_logprobs")
        if not isinstance(candidates, list):
            raise ResponseError("Missing pre-sampling local log-probabilities.")
        labels: dict[str, float] = {}
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ResponseError("Invalid local candidate record.")
            label = candidate.get("token")
            if label not in expected:
                continue
            score = candidate.get("logprob")
            if (
                label in labels
                or not isinstance(score, int | float)
                or isinstance(score, bool)
                or not math.isfinite(score)
                or score > 0
            ):
                raise ResponseError("Invalid local label log-probability.")
            labels[label] = float(score)
        if labels.keys() != set(expected):
            raise _MissingLabelScores("All exact option-label scores are required.")
        # Softmax over the two option logits; the vocabulary normalizer cancels.
        maximum = max(labels.values())
        values = {
            label: math.exp((score - maximum) / temperature) for label, score in labels.items()
        }
        total = sum(values.values())
        return {label: value / total for label, value in values.items()}

    def _parse_or_expand(
        self,
        body: bytes,
        request: DecisionRequest,
        request_id: str | None,
        requested_logprobs: int,
    ) -> DecisionResponse:
        try:
            return self._parse_batch(body, request, request_id)
        except _MissingLabelScores as error:
            if requested_logprobs >= 512:
                raise
            # A very unlikely option can fall outside the top-N vocabulary
            # list. Ask the engine to retry with a wider list; do not infer a
            # score or hide an extra request/its usage inside this provider.
            self.top_logprobs = 512
            raise ProviderError(
                "local_label_scores_incomplete",
                retryable=True,
                billing_unknown=False,
                usage=error.usage,
            ) from None

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        started = time.monotonic()
        self.check(timeout=timeout, max_response_bytes=max_response_bytes)
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise ProviderError("request_timeout", retryable=True, billing_unknown=False)
        payload = self.payload(request)
        body, request_id = self._request("POST", self.url, payload, remaining, max_response_bytes)
        return self._parse_or_expand(body, request, request_id, payload["n_probs"])

    async def aevaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        try:
            async with asyncio.timeout(timeout):
                await self.acheck(timeout=timeout, max_response_bytes=max_response_bytes)
                payload = self.payload(request)
                body, request_id = await self._arequest(
                    "POST", self.url, payload, timeout, max_response_bytes
                )
                return self._parse_or_expand(body, request, request_id, payload["n_probs"])
        except TimeoutError:
            raise ProviderError("request_timeout", retryable=True) from None
