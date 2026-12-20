"""Pure request planning. No credentials or network access required."""

import json
import math
from collections.abc import Sequence

from .errors import ConfigurationError, ValidationError
from .models import (
    DecisionRequest,
    Plan,
    SourceRange,
)
from .policy import PruningPolicy
from .providers.base import ProviderInfo, RequestTokenEstimator


def estimated_tokens(value: str) -> int:
    # Conservative heuristic, not a provider tokenizer or a guaranteed upper bound.
    return math.ceil(len(value.encode("utf-8", errors="surrogatepass")) / 2)


def request_tokens(request: DecisionRequest, framing: int = 256) -> int:
    questions = json.dumps(
        [
            {
                "name": q.name,
                "instructions": q.instructions,
                "type": "choice" if q.options else "predicate",
                **({"options": q.options, "option_index": q.option_index} if q.options else {}),
            }
            for q in request.questions
        ],
        ensure_ascii=True,
    )
    return estimated_tokens(request.state) + estimated_tokens(questions) + framing


def estimate_request(provider: ProviderInfo, request: DecisionRequest) -> int:
    if isinstance(provider, RequestTokenEstimator):
        return provider.estimate_request_tokens(request)
    return request_tokens(request, provider.capabilities.framing_tokens)


def make_plan(
    text: str,
    provider: ProviderInfo,
    policy: PruningPolicy,
    *,
    goal: str | None = None,
    protected_ranges: tuple[SourceRange, ...] = (),
    source_ids: Sequence[str] | None = None,
) -> Plan:
    if not isinstance(text, str):
        raise TypeError("text must be a Python str.")
    if goal is not None and (not isinstance(goal, str) or not goal.strip()):
        raise ValidationError("goal must be a nonempty string when supplied.")
    if goal is None and (source_ids is not None or policy.min_sources is not None):
        raise ValidationError("Source grouping requires a goal.")
    resolved = policy._resolve(goal)
    if provider.capabilities.supports_passage_selection:
        if goal is not None or policy.thorough or policy.max_output_tokens is not None:
            raise ConfigurationError("Use a scoring provider for goals, verification or budgets.")
        from .selection import selection_plan

        return selection_plan(text, provider, resolved, protected_ranges)
    if not provider.capabilities.supports_shared_scoring:
        raise ConfigurationError("Unified pruning requires shared scoring.")
    from .inline_pruning import make_inline_plan

    return make_inline_plan(text, provider, resolved, goal, protected_ranges, source_ids)
