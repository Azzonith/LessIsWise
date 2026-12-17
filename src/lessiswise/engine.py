"""Shared pure pipeline with separate synchronous and asynchronous I/O."""

import asyncio
import math
import time
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Self

from .accounting import TargetProfile, count_tokens, usage_cost
from .errors import ConfigurationError, InvariantError, ProviderError, ResponseError
from .inline_pruning import INLINE_SEGMENTER, budget_report, inline_program
from .models import (
    CostReport,
    DecisionRequest,
    DecisionResponse,
    ExecutionLimits,
    Plan,
    ProviderUsage,
    PruneResult,
    PruneStats,
    SourceMapEntry,
    SourceRange,
    SpanDecision,
    Status,
    text_hash,
)
from .passage_selection import PROMPT_VERSION as SELECTION_PROMPT_VERSION
from .passage_spans import SPAN_SEGMENTER
from .planning import estimate_request, make_plan
from .policy import PruningPolicy
from .providers.base import AsyncDecisionProvider, DecisionProvider, ProviderInfo
from .rendering import PassageOutcome, identity_map, render
from .segmentation import SEGMENTER_VERSION
from .staged_pruning import STAGED_SEGMENTER


@dataclass
class _Run:
    text: str
    goal: str | None
    policy: PruningPolicy
    plan: Plan
    started: float
    attempts: int = 0
    provider_seconds: float = 0
    responses: list[DecisionResponse] = field(default_factory=list)
    usage: list[ProviderUsage] = field(default_factory=list)
    answers: dict[str, float] = field(default_factory=dict)
    billing_unknown: bool = False
    estimated_spend_usd: Decimal = Decimal(0)
    passage_outcome: PassageOutcome | None = None


class _Engine:
    def __init__(
        self,
        provider: ProviderInfo,
        *,
        policy: PruningPolicy | None = None,
        limits: ExecutionLimits | None = None,
        target: TargetProfile | None = None,
    ) -> None:
        self._info = provider
        self.policy = policy or PruningPolicy.preserve_facts()
        self.limits = limits or ExecutionLimits()
        self.target = target
        self._closed = False

    def _token_cost(self, inputs: int, outputs: int) -> Decimal:
        prices = self._info.pricing
        assert prices is not None
        rate = max(
            prices.input_per_million,
            prices.cached_input_per_million or Decimal(0),
            prices.cache_write_per_million or Decimal(0),
        )
        return (inputs * rate + outputs * prices.output_per_million) / Decimal(1_000_000)

    def _estimated_cost(self, plan: Plan) -> Decimal | None:
        if not plan.requests and not plan.reserved_requests:
            return Decimal(0)
        if self._info.pricing is None:
            return None
        inputs = sum(plan.estimated_input_tokens) + plan.reserved_input_tokens
        outputs = sum(len(r.questions) * 64 for r in plan.requests) + plan.reserved_output_tokens
        return self._token_cost(inputs, outputs) * self.limits.max_attempts_per_batch

    def plan(
        self,
        text: str,
        *,
        goal: str | None = None,
        policy: PruningPolicy | None = None,
        protected_ranges: tuple[SourceRange, ...] = (),
        source_ids: Sequence[str] | None = None,
    ) -> Plan:
        if self._closed:
            raise ConfigurationError("This pruner is closed.")
        plan = make_plan(
            text,
            self._info,
            policy or self.policy,
            goal=goal,
            protected_ranges=protected_ranges,
            source_ids=source_ids,
        )
        plan = replace(
            plan,
            estimated_cost_usd=None if plan.deferred_stages else self._estimated_cost(plan),
        )
        if plan.skip_reason:
            return plan
        if len(plan.requests) + plan.reserved_requests > self.limits.max_provider_requests:
            return replace(plan, skip_reason="request_budget")
        estimate = self._estimated_cost(plan)
        if self.limits.max_estimated_cost_usd is not None:
            if estimate is None:
                return replace(plan, skip_reason="pricing_required_for_cost_limit")
            if estimate > self.limits.max_estimated_cost_usd:
                return replace(plan, skip_reason="estimated_cost_limit")
        if self.target and self.target.input_per_million is not None and estimate is not None:
            maximum_saving = (
                count_tokens(self.target.counter, text)
                * self.target.input_per_million
                / Decimal(1_000_000)
            )
            if estimate > 0 and maximum_saving <= estimate:
                return replace(plan, skip_reason="uneconomic_upper_bound")
        return plan

    def _start(
        self,
        text: str,
        goal: str | None,
        policy: PruningPolicy | None,
        protected_ranges: tuple[SourceRange, ...],
        source_ids: Sequence[str] | None,
        max_output_tokens: int | None = None,
    ) -> _Run:
        started = time.monotonic()
        selected = policy or self.policy
        if max_output_tokens is not None:
            selected = replace(selected, max_output_tokens=max_output_tokens)
        plan = self.plan(
            text,
            goal=goal,
            policy=selected,
            protected_ranges=protected_ranges,
            source_ids=source_ids,
        )
        return _Run(text, goal, selected, plan, started)

    def _remaining(self, run: _Run) -> float:
        remaining = self.limits.deadline_seconds - (time.monotonic() - run.started)
        if remaining <= 0:
            raise ProviderError("deadline", billing_unknown=False)
        if run.attempts >= self.limits.max_provider_requests:
            raise ProviderError("request_budget", billing_unknown=False)
        return remaining

    def _record_usage(
        self, run: _Run, request: DecisionRequest, usage: ProviderUsage | None
    ) -> None:
        if usage is not None:
            run.usage.append(usage)
        if self._info.pricing is None or not run.policy.uses_passage_roles:
            return
        # A deferred stage must pay for prior attempts, never unused reservations.
        # Keep estimates separate from reported usage and the final billing report.
        usage = usage or ProviderUsage()
        cost = usage_cost(usage, self._info.pricing)
        if cost is None:
            inputs = usage.input_tokens
            outputs = usage.output_tokens
            cost = self._token_cost(
                inputs if inputs is not None else estimate_request(self._info, request),
                outputs if outputs is not None else len(request.questions) * 64,
            )
        run.estimated_spend_usd += cost

    def _accept(self, run: _Run, request: DecisionRequest, response: DecisionResponse) -> None:
        try:
            expected = {question.name for question in request.questions}
            if set(response.answers) != expected:
                raise ResponseError("Provider answers do not match the requested questions.")
            if not isinstance(response.model, str) or not response.model:
                raise ResponseError("Provider did not identify its model.")
            for value in response.answers.values():
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ResponseError("Provider returned an invalid probability.")
        except ResponseError as error:
            error.usage = response.usage
            raise
        run.responses.append(response)
        self._record_usage(run, request, response.usage)
        run.answers.update(response.answers)

    def _record_failure(
        self, run: _Run, request: DecisionRequest, error: ProviderError | ResponseError
    ) -> None:
        unknown = error.billing_unknown if isinstance(error, ProviderError) else error.usage is None
        run.billing_unknown |= unknown
        if error.usage is not None or unknown:
            self._record_usage(run, request, error.usage)

    def _delay(self, run: _Run, error: ProviderError, attempt: int) -> float:
        if not error.retryable or attempt + 1 >= self.limits.max_attempts_per_batch:
            raise error
        remaining = self._remaining(run)
        delay = error.retry_after if error.retry_after is not None else 0.1 * 2**attempt
        if delay >= remaining:
            raise ProviderError("deadline", billing_unknown=False)
        return delay

    def _result(
        self,
        run: _Run,
        status: Status,
        reason: str,
        decisions: tuple[SpanDecision, ...] | None = None,
        output_mapping: tuple[str, tuple[SourceMapEntry, ...]] | None = None,
    ) -> PruneResult:
        if status == Status.PRUNED and decisions is not None:
            output, mapping = (
                output_mapping
                if output_mapping is not None
                else render(
                    run.text,
                    tuple(d.source for d in decisions if d.keep),
                    run.plan.protected_ranges,
                )
            )
        else:
            output, mapping = run.text, identity_map(run.text)
            decisions = tuple(
                SpanDecision(unit.id, unit.source, True, reason) for unit in run.plan.units
            )
        input_tokens = output_tokens = None
        basis = "unavailable"
        if self.target:
            input_tokens = count_tokens(self.target.counter, run.text)
            output_tokens = (
                input_tokens if output == run.text else count_tokens(self.target.counter, output)
            )
            basis = self.target.counter.basis
            if self.target.counter.exact and output_tokens > input_tokens:
                return self._result(run, Status.FALLBACK, "token_expansion")
        if output == run.text and status == Status.PRUNED:
            status, reason = Status.UNCHANGED, "all_retained"
        costs = [usage_cost(item, self._info.pricing) for item in run.usage]
        complete = not run.billing_unknown and all(cost is not None for cost in costs)
        known = sum((cost for cost in costs if cost is not None), Decimal(0))
        total = known if complete else None
        net_saving = None
        if (
            self.target is not None
            and self.target.input_per_million is not None
            and total is not None
            and input_tokens is not None
            and output_tokens is not None
        ):
            net_saving = (input_tokens - output_tokens) * self.target.input_per_million / Decimal(
                1_000_000
            ) - total
        warnings = ["experimental_policy: deletion thresholds have not been calibrated"]
        if run.policy.profile == "model-v1":
            warnings[0] = "experimental_policy: model decisions use uncalibrated majority cutoffs"
        if self._info.capabilities.supports_passage_selection:
            warnings[0] = (
                "experimental_policy: passage selection can retain or remove text incorrectly"
            )
        if self._info.name == "fixture":
            warnings.append("fixture_scores: offline replay does not measure model quality")
        if not self.target:
            warnings.append("target_tokens_unavailable: only character reduction is measured")
        if run.attempts and not complete:
            warnings.append("cost_incomplete: pricing or billed usage is unavailable")
        if self.target and not self.target.counter.exact:
            warnings.append("estimated_tokens: token non-expansion is not guaranteed")
        passage_audit = run.passage_outcome[2] if run.passage_outcome else None
        budget_info = None
        if run.policy.max_output_tokens is not None:
            budget_info = budget_report(
                output,
                run.policy,
                self.target.counter if self.target else None,
                output_tokens,
                decisions or (),
            )
            if passage_audit is not None:
                passage_audit = {**passage_audit, "budget_pruning": budget_info}
            if not budget_info["exact_counter"]:
                warnings.append(
                    "budget_tokens_estimated: configure TargetProfile(TiktokenCounter(...)) "
                    "for exact token budgets"
                )
            if not budget_info["budget_met"]:
                warnings.append("budget_exceeded: retained text exceeds the output token target")
        if passage_audit is not None:
            coverage_info = passage_audit.get("coverage")
            if isinstance(coverage_info, dict) and not coverage_info.get("complete", True):
                if reason_skipped := coverage_info.get("refinement_skip_reason"):
                    warnings.append(
                        f"partial_coverage: sentence refinement skipped ({reason_skipped})"
                    )
                elif reason_skipped := coverage_info.get("verification_skip_reason"):
                    warnings.append(f"partial_coverage: verification skipped ({reason_skipped})")
                else:
                    warnings.append(
                        "partial_coverage: some windows exceeded context limits and were "
                        "retained verbatim"
                    )
        if passage_audit is not None and status == Status.FALLBACK:
            if isinstance(coverage_info, dict) and "adaptive" in coverage_info:
                # The attempted selections are no longer the source set of the returned text.
                coverage_info = dict(coverage_info)
                coverage_info.pop("adaptive")
                passage_audit = {**passage_audit, "coverage": coverage_info}
            passage_audit = {
                **passage_audit,
                "output_rolled_back": True,
                "approved_edits": [],
                "scope_removals": [],
                **(
                    {
                        "role_passages": [
                            {**item, "removed": False, "budget_removed": False}
                            for item in passage_audit["role_passages"]
                        ]
                    }
                    if "role_passages" in passage_audit
                    else {}
                ),
                "candidates": [{**item, "applied": False} for item in passage_audit["candidates"]],
            }
        return PruneResult(
            output,
            status,
            reason,
            decisions or (),
            mapping,
            PruneStats(
                len(run.text),
                len(output),
                input_tokens,
                output_tokens,
                basis,
                run.attempts,
                time.monotonic() - run.started,
                run.provider_seconds,
                tuple(run.usage),
            ),
            CostReport(total, known, complete, net_saving, run.plan.estimated_cost_usd),
            {
                "source_sha256": text_hash(run.text),
                "goal_sha256": text_hash(run.goal) if run.goal else None,
                "mode": run.policy.mode,
                "policy": {
                    "profile": run.policy.profile,
                    "calibrated": False,
                    "delete_threshold": run.policy.delete_threshold,
                    "retain_threshold": run.policy.retain_threshold,
                    "passage_information_threshold": run.policy.passage_information_threshold,
                    "preserve_tone": run.policy.preserve_tone,
                    "remove_boilerplate": run.policy.remove_boilerplate,
                    "remove_contact_details": run.policy.remove_contact_details,
                    "shared_scoring": run.policy.shared_scoring,
                    "passage_strategy": run.policy.passage_strategy,
                },
                "prompt_version": (
                    SELECTION_PROMPT_VERSION
                    if self._info.capabilities.supports_passage_selection
                    else run.policy.prompt_version
                ),
                "segmenter_version": (
                    (passage_audit or {}).get("passage_segmenter", INLINE_SEGMENTER)
                    if run.policy.passage_strategy == "inline"
                    and not self._info.capabilities.supports_passage_selection
                    else SPAN_SEGMENTER
                    if run.policy.shared_scoring
                    else STAGED_SEGMENTER
                    if run.policy.uses_passage_roles
                    else SEGMENTER_VERSION
                ),
                **(
                    {"coverage": passage_audit["coverage"]}
                    if passage_audit is not None and passage_audit.get("coverage") is not None
                    else {}
                ),
                **({"budget_pruning": budget_info} if budget_info is not None else {}),
                **({"passage_pruning": passage_audit} if passage_audit is not None else {}),
                "provider": self._info.name,
                "requested_model": self._info.model,
                "reported_models": sorted({r.model for r in run.responses}),
                "target_scenario": self.target.scenario if self.target else None,
            },
            tuple(warnings),
        )

    def _apply(self, run: _Run) -> PruneResult:
        if run.passage_outcome is not None:
            decisions, output, _ = run.passage_outcome
            return self._result(run, Status.PRUNED, "validated_passage_edits", decisions, output)
        decisions = tuple(run.policy.decide(unit, run.answers) for unit in run.plan.units)
        return self._result(run, Status.PRUNED, "selected_spans", decisions)

    def _check_fine_budget(self, run: _Run, plan: Plan) -> str | None:
        """Recheck the actual retained-text stage before any fine inference."""
        if time.monotonic() - run.started >= self.limits.deadline_seconds:
            return "deadline"
        if (
            run.attempts + len(plan.requests) + plan.reserved_requests
            > self.limits.max_provider_requests
        ):
            return "request_budget"
        future = self._estimated_cost(plan)
        estimate = run.estimated_spend_usd + future if future is not None else None
        if self.limits.max_estimated_cost_usd is not None:
            if estimate is None:
                return "pricing_required_for_cost_limit"
            if estimate > self.limits.max_estimated_cost_usd:
                return "estimated_cost_limit"
        if self.target and self.target.input_per_million is not None and estimate is not None:
            maximum_saving = (
                count_tokens(self.target.counter, run.text)
                * self.target.input_per_million
                / Decimal(1_000_000)
            )
            if estimate > 0 and maximum_saving <= estimate:
                return "uneconomic_upper_bound"
        run.plan = replace(run.plan, estimated_cost_usd=estimate, deferred_stages=())
        return None

    def _request_waves(self, run: _Run) -> Iterator[tuple[DecisionRequest, ...]]:
        if not run.policy.uses_passage_roles:
            for req in run.plan.requests:
                yield (req,)
            return
        program: Generator[
            DecisionRequest | tuple[DecisionRequest, ...], Mapping[str, float], PassageOutcome
        ]
        if (
            run.policy.passage_strategy == "inline"
            and not self._info.capabilities.supports_passage_selection
        ):
            program = inline_program(
                run.text,
                run.plan,
                self._info,
                run.policy,
                run.goal,
                check_fine_budget=lambda plan: self._check_fine_budget(run, plan),
                token_counter=self.target.counter if self.target is not None else None,
            )
        else:
            from .staged_pruning import staged_program

            program = staged_program(
                run.text,
                run.plan,
                self._info,
                run.policy,
                run.goal,
                check_fine_budget=lambda plan: self._check_fine_budget(run, plan),
            )
        try:
            item = next(program)
        except StopIteration as finished:
            run.passage_outcome = finished.value
            return
        while True:
            wave = item if isinstance(item, tuple) else (item,)
            yield wave
            needed = {q.name: run.answers[q.name] for req in wave for q in req.questions}
            try:
                item = program.send(needed)
            except StopIteration as finished:
                run.passage_outcome = finished.value
                return

    def _fallback(
        self, run: _Run, error: ProviderError | ResponseError | InvariantError
    ) -> PruneResult:
        if run.policy.on_provider_error == "raise":
            raise error
        reason = (
            error.code
            if isinstance(error, ProviderError)
            else ("invalid_response" if isinstance(error, ResponseError) else "invariant_failure")
        )
        return self._result(run, Status.FALLBACK, reason)


class Pruner(_Engine):
    """Synchronous engine; does not create or run an asyncio event loop."""

    def __init__(
        self,
        provider: DecisionProvider,
        *,
        policy: PruningPolicy | None = None,
        limits: ExecutionLimits | None = None,
        target: TargetProfile | None = None,
    ) -> None:
        super().__init__(provider, policy=policy, limits=limits, target=target)
        self.provider = provider

    def prune(
        self,
        text: str,
        *,
        goal: str | None = None,
        policy: PruningPolicy | None = None,
        protected_ranges: tuple[SourceRange, ...] = (),
        source_ids: Sequence[str] | None = None,
        max_output_tokens: int | None = None,
    ) -> PruneResult:
        run = self._start(
            text, goal, policy, protected_ranges, source_ids, max_output_tokens=max_output_tokens
        )
        if run.plan.skip_reason:
            return self._result(run, Status.SKIPPED, run.plan.skip_reason)
        try:
            for wave in self._request_waves(run):
                for request in wave:
                    for attempt in range(self.limits.max_attempts_per_batch):
                        remaining = self._remaining(run)
                        run.attempts += 1
                        started = time.monotonic()
                        try:
                            response = self.provider.evaluate(
                                request,
                                timeout=min(remaining, self.limits.timeout_seconds),
                                max_response_bytes=self.limits.max_response_bytes,
                            )
                            self._accept(run, request, response)
                        except ProviderError as error:
                            self._record_failure(run, request, error)
                            delay = self._delay(run, error, attempt)
                        except ResponseError as error:
                            self._record_failure(run, request, error)
                            raise
                        else:
                            if time.monotonic() - run.started > self.limits.deadline_seconds:
                                raise ProviderError("deadline", billing_unknown=False)
                            break
                        finally:
                            run.provider_seconds += time.monotonic() - started
                        time.sleep(delay)
            return self._apply(run)
        except (ProviderError, ResponseError, InvariantError) as error:
            return self._fallback(run, error)

    def close(self) -> None:
        if self._closed:
            return
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()
        self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise ConfigurationError("This pruner is closed.")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class AsyncPruner(_Engine):
    """Async engine with cancellation propagation and a bounded overall deadline."""

    def __init__(
        self,
        provider: AsyncDecisionProvider,
        *,
        policy: PruningPolicy | None = None,
        limits: ExecutionLimits | None = None,
        target: TargetProfile | None = None,
    ) -> None:
        super().__init__(provider, policy=policy, limits=limits, target=target)
        self.provider = provider

    async def _run_one(self, run: _Run, request: DecisionRequest) -> None:
        for attempt in range(self.limits.max_attempts_per_batch):
            remaining = self._remaining(run)
            run.attempts += 1
            started = time.monotonic()
            try:
                async with asyncio.timeout(remaining):
                    response = await self.provider.aevaluate(
                        request,
                        timeout=min(remaining, self.limits.timeout_seconds),
                        max_response_bytes=self.limits.max_response_bytes,
                    )
                self._accept(run, request, response)
            except TimeoutError:
                error = ProviderError("deadline")
                self._record_failure(run, request, error)
                raise error from None
            except ProviderError as error:
                self._record_failure(run, request, error)
                delay = self._delay(run, error, attempt)
            except ResponseError as error:
                self._record_failure(run, request, error)
                raise
            else:
                return
            finally:
                run.provider_seconds += time.monotonic() - started
            await asyncio.sleep(delay)

    async def prune(
        self,
        text: str,
        *,
        goal: str | None = None,
        policy: PruningPolicy | None = None,
        protected_ranges: tuple[SourceRange, ...] = (),
        source_ids: Sequence[str] | None = None,
        max_output_tokens: int | None = None,
    ) -> PruneResult:
        run = self._start(
            text, goal, policy, protected_ranges, source_ids, max_output_tokens=max_output_tokens
        )
        if run.plan.skip_reason:
            return self._result(run, Status.SKIPPED, run.plan.skip_reason)
        try:
            concurrency = max(1, self._info.capabilities.max_concurrency)
            for wave in self._request_waves(run):
                if len(wave) == 1 or concurrency == 1:
                    for request in wave:
                        await self._run_one(run, request)
                else:
                    semaphore = asyncio.Semaphore(concurrency)

                    async def bounded(
                        req: DecisionRequest, sem: asyncio.Semaphore = semaphore
                    ) -> None:
                        async with sem:
                            await self._run_one(run, req)

                    try:
                        async with asyncio.TaskGroup() as group:
                            for request in wave:
                                group.create_task(bounded(request))
                    except* (ProviderError, ResponseError, InvariantError) as group_error:
                        raise group_error.exceptions[0] from None
            return self._apply(run)
        except (ProviderError, ResponseError, InvariantError) as error:
            return self._fallback(run, error)

    async def aclose(self) -> None:
        if self._closed:
            return
        close = getattr(self.provider, "aclose", None)
        if callable(close):
            await close()
        self._closed = True

    async def __aenter__(self) -> Self:
        if self._closed:
            raise ConfigurationError("This pruner is closed.")
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()
