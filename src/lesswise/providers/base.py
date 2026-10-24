"""Provider protocols; importing these requires no HTTP dependency."""

from typing import Protocol, runtime_checkable

from ..models import (
    DecisionRequest,
    DecisionResponse,
    PriceSchedule,
    ProviderCapabilities,
)


class ProviderInfo(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def capabilities(self) -> ProviderCapabilities: ...

    @property
    def pricing(self) -> PriceSchedule | None: ...


@runtime_checkable
class RequestTokenEstimator(Protocol):
    """Optional estimate for providers whose wire payload repeats the input state."""

    def estimate_request_tokens(self, request: DecisionRequest) -> int: ...


@runtime_checkable
class PolicyProfileValidator(Protocol):
    def validate_policy_profile(self, profile: str) -> None: ...


class DecisionProvider(ProviderInfo, Protocol):
    def evaluate(
        self,
        request: DecisionRequest,
        *,
        timeout: float,
        max_response_bytes: int,
    ) -> DecisionResponse: ...


class AsyncDecisionProvider(ProviderInfo, Protocol):
    async def aevaluate(
        self,
        request: DecisionRequest,
        *,
        timeout: float,
        max_response_bytes: int,
    ) -> DecisionResponse: ...
