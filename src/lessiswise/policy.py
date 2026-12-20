"""User constraints for the unified extractive planner."""

import math
from dataclasses import dataclass, fields
from typing import Literal

from .errors import ConfigurationError
from .models import Mode

GOALS: dict[str, str] = {
    "support_ticket": (
        "Preserve only details relevant to resolving the support ticket (issues, symptoms, "
        "environments, identifiers, error messages, constraints, and requests). Exclude "
        "personal/contact information, greetings, sign-offs, disclaimers, and small talk."
    ),
    "facts": (
        "Preserve all substantive facts, requests, issues, identifiers, values, conditions, "
        "constraints, negations, and code. Remove routine greetings, sign-offs, disclaimers, "
        "boilerplate, and unrelated small talk."
    ),
    "technical": (
        "Preserve only technical facts, errors, configurations, commands, code, identifiers, "
        "and operational constraints. Exclude conversational framing, personal details, "
        "and boilerplate."
    ),
}


DEFAULT_SENTENCE_WINDOW_CHARS = 3500
DEFAULT_PARAGRAPH_WINDOW_CHARS = 16_000


@dataclass(frozen=True, slots=True)
class PruningPolicy:
    """Optional constraints. The engine selects the scoring units from the input and goal."""

    delete_threshold: float = 0.55
    thorough: bool = False
    preserve_tone: bool = False
    remove_boilerplate: bool = True
    remove_contact_details: bool = False
    max_output_tokens: int | None = None
    min_keep_probability: float = 1.0
    min_sources: int | None = None
    window_chars: int | None = DEFAULT_SENTENCE_WINDOW_CHARS
    on_provider_error: Literal["keep", "raise"] = "keep"

    def __post_init__(self) -> None:
        for name in ("preserve_tone", "remove_boilerplate", "remove_contact_details", "thorough"):
            if type(getattr(self, name)) is not bool:
                raise ConfigurationError(f"{name} must be a boolean.")
        for name, minimum in (("max_output_tokens", 1), ("window_chars", 256), ("min_sources", 0)):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < minimum):
                raise ConfigurationError(f"{name} must be an integer >= {minimum}.")
        for name, lower in (("delete_threshold", 0.5), ("min_keep_probability", 0.0)):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not lower <= value <= 1
            ):
                raise ConfigurationError(f"{name} must be between {lower} and 1.")
        if self.on_provider_error not in ("keep", "raise"):
            raise ConfigurationError("on_provider_error must be keep or raise.")

    def _resolve(self, goal: str | None) -> "_Policy":
        return _Policy(
            **{f.name: getattr(self, f.name) for f in fields(PruningPolicy)},
            mode="task_focused" if goal is not None else "preserve_facts",
        )


@dataclass(frozen=True, slots=True)
class _Policy(PruningPolicy):
    """Internal, bound to one call. A reused Pruner never inherits a previous goal."""

    mode: Mode = "preserve_facts"

    @property
    def passage_cleanup(self) -> bool:
        return self.mode == "task_focused" or self.remove_boilerplate or self.remove_contact_details

    @property
    def prompt_version(self) -> str:
        return "inline-task-focused-v1" if self.mode == "task_focused" else "inline-marked-spans-v1"
