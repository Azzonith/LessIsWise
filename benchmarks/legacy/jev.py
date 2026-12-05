"""TypeSafe Jev System One wire adapter."""

from typing import Any

from lessiswise.errors import ConfigurationError, ResponseError
from lessiswise.models import DecisionRequest, DecisionResponse, ProviderCapabilities, ProviderUsage
from lessiswise.providers.remote import RemoteProvider, probability


class JevProvider(RemoteProvider):
    name = "jev"
    environment_key = "TYPESAFE_API_KEY"
    default_url = "https://api.typesafe.ai/v1/systemone"
    capabilities = ProviderCapabilities(64_000, 32_000, 10_000)

    def payload(self, request: DecisionRequest) -> dict[str, Any]:
        if any(question.options for question in request.questions):
            raise ConfigurationError("This adapter currently supports predicate readouts only.")
        return {
            "model": self.model,
            "state": request.state,
            "questions": {
                question.name: {"type": "noul", "instructions": question.instructions}
                for question in request.questions
            },
        }

    def parse(
        self, data: dict[str, Any], usage: ProviderUsage, request: DecisionRequest | None = None
    ) -> DecisionResponse:
        raw = data.get("answers")
        model = data.get("model")
        if not isinstance(raw, dict) or not isinstance(model, str) or not model:
            raise ResponseError("Invalid Jev response envelope.")
        answers: dict[str, float] = {}
        for name, answer in raw.items():
            if (
                not isinstance(name, str)
                or not isinstance(answer, dict)
                or answer.get("type") != "noul"
            ):
                raise ResponseError("Expected Jev noul answers.")
            answers[name] = probability(answer.get("noul"))
        return DecisionResponse(answers, model, usage)
