"""OpenAI Decisions wire adapter; no Responses API substitution."""

from typing import Any

from ..errors import ConfigurationError, ResponseError
from ..models import DecisionRequest, DecisionResponse, ProviderCapabilities, ProviderUsage
from .remote import RemoteProvider, probability


class OpenAIDecisionsProvider(RemoteProvider):
    name = "openai"
    environment_key = "OPENAI_API_KEY"
    default_url = "https://api.openai.com/v1/decisions"
    # Conservative local token budget; 400 questions is the documented API limit.
    capabilities = ProviderCapabilities(32_000, 32_000, 400)

    def __init__(self, *, model: str = "gpt-6-luna", **kwargs: Any) -> None:
        if model != "gpt-6-luna":
            raise ConfigurationError("This Decisions adapter currently supports gpt-6-luna.")
        super().__init__(model=model, **kwargs)

    def payload(self, request: DecisionRequest) -> dict[str, Any]:
        if any(question.options for question in request.questions):
            raise ConfigurationError("This adapter currently supports predicate readouts only.")
        return {
            "model": self.model,
            "input": request.state,
            "questions": [
                {"name": question.name, "type": "predicate", "instructions": question.instructions}
                for question in request.questions
            ],
        }

    def parse(self, data: dict[str, Any], usage: ProviderUsage) -> DecisionResponse:
        raw = data.get("answers")
        model = data.get("model")
        if not isinstance(raw, list) or not isinstance(model, str) or not model:
            raise ResponseError("Invalid OpenAI Decisions response envelope.")
        answers: dict[str, float] = {}
        for answer in raw:
            if not isinstance(answer, dict) or answer.get("type") != "predicate":
                raise ResponseError("Expected Decisions predicates; refusals retain the original.")
            name = answer.get("name")
            if not isinstance(name, str) or name in answers:
                raise ResponseError("Invalid or duplicate Decisions answer name.")
            answers[name] = probability(answer.get("probability"))
        return DecisionResponse(answers, model, usage)
