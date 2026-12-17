"""LessIsWise: traceable, verbatim extractive text pruning powered by Decider models."""

from .accounting import TargetProfile, TiktokenCounter, TokenCounter
from .engine import AsyncPruner, Pruner
from .errors import (
    ConfigurationError,
    LessIsWiseError,
    ProviderError,
    ResponseError,
    ValidationError,
)
from .inline_pruning import prepare_rag_context
from .models import ExecutionLimits, PriceSchedule, PruneResult, SourceRange, Status
from .policy import GOALS, PruningPolicy

__version__ = "0.2.1"

__all__ = [
    "AsyncPruner",
    "ConfigurationError",
    "ExecutionLimits",
    "GOALS",
    "LessIsWiseError",
    "PriceSchedule",
    "ProviderError",
    "PruneResult",
    "Pruner",
    "PruningPolicy",
    "ResponseError",
    "SourceRange",
    "Status",
    "TargetProfile",
    "TiktokenCounter",
    "TokenCounter",
    "ValidationError",
    "prepare_rag_context",
]
