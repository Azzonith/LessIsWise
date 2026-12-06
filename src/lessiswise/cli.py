"""Small CLI over the same public pipeline; plan never needs credentials."""

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

from . import (
    ConfigurationError,
    ExecutionLimits,
    LessIsWiseError,
    PriceSchedule,
    Pruner,
    PruningPolicy,
    SourceRange,
    TargetProfile,
    TiktokenCounter,
    ValidationError,
    __version__,
)
from .providers import FixtureProvider, OpenAIDecisionsProvider, PerplexityDecisionsProvider


def _decimal(value: str) -> Decimal:
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Expected a nonnegative decimal.") from None
    if not result.is_finite() or result < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative decimal.")
    return result


def _range(value: str) -> SourceRange:
    try:
        start, end = value.split(":")
        return SourceRange(int(start), int(end))
    except ValueError, LessIsWiseError:
        raise argparse.ArgumentTypeError("Expected a valid START:END source range.") from None


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="liw",
        description="Traceable extractive text pruning powered by Decider models.",
    )
    root.add_argument("--version", action="version", version=f"liw {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    web = commands.add_parser("web", help="Serve the two-pane text cleaner on localhost")
    web.add_argument("--port", type=int, default=8088)
    web.add_argument("--openai", action="store_true", help=argparse.SUPPRESS)
    api = commands.add_parser("serve", help="Serve the versioned pruning API")
    api.add_argument("--backend", choices=("openai", "perplexity", "flash"), required=True)
    api.add_argument("--model", help="Explicit model for the perplexity backend")
    api.add_argument("--checkpoint", type=Path, help="Flash v1.3 checkpoint directory")
    api.add_argument("--device", default="cuda", help="PyTorch device for Flash")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--max-in-flight", type=int, help="Maximum active and queued cleanups")
    api.add_argument("--metrics", action="store_true", help="Expose Prometheus metrics at /metrics")
    for command in ("prune", "plan"):
        sub = commands.add_parser(command)
        sub.add_argument("input", help="UTF-8 file path, or - for stdin")
        sub.add_argument("--provider", required=True, choices=("fixture", "openai", "perplexity"))
        sub.add_argument(
            "--model", help="Explicit provider model; defaults to the documented profile"
        )
        sub.add_argument("--fixture", type=Path, help="Fixture JSON; required for fixture provider")
        sub.add_argument("--endpoint", help="Full remote endpoint URL")
        sub.add_argument(
            "--mode", choices=("preserve-facts", "task-focused"), default="preserve-facts"
        )
        sub.add_argument("--goal")
        sub.add_argument("--protect", action="append", type=_range, default=[])
        sub.add_argument("--preserve-tone", action="store_true")
        sub.add_argument(
            "--policy-profile",
            choices=("experimental-v1", "model-v1", "word-v1"),
            default="experimental-v1",
            help="Choose conservative passage pruning or a model-driven cleanup profile",
        )
        sub.add_argument("--delete-threshold", type=float)
        sub.add_argument("--retain-threshold", type=float)
        sub.add_argument("--max-word-candidates", type=int)
        sub.add_argument("--max-validation-rounds", type=int)
        sub.add_argument(
            "--remove-boilerplate",
            action="store_true",
            help="Remove model-classified routine ancillary passages; model-v1 or word-v1",
        )
        sub.add_argument(
            "--remove-contact-details",
            action="store_true",
            help="Remove routine emails and phone numbers used as contact details "
            "(model-v1 or word-v1)",
        )
        sub.add_argument(
            "--thorough",
            action="store_true",
            help="Verify proposed removals with compact preservation checks (model-v1)",
        )
        sub.add_argument(
            "--max-output-tokens",
            type=int,
            help="Probability-ranked target output token budget (model-v1 inline)",
        )
        sub.add_argument(
            "--min-keep-probability",
            type=float,
            default=1.0,
            help="Safety floor for --max-output-tokens (default 1.0 strict budget)",
        )
        sub.add_argument(
            "--window-chars",
            type=int,
            default=None,
            help=(
                "Paragraph-aligned window size in characters "
                "(default 3500 sentence, 16000 paragraph)"
            ),
        )
        sub.add_argument(
            "--granularity",
            choices=("sentence", "paragraph", "two-stage"),
            default=None,
            help=(
                "Span granularity for inline pruning "
                "(default two-stage for task-focused, sentence otherwise)"
            ),
        )
        sub.add_argument(
            "--strict", action="store_true", help="Raise provider failures instead of keeping"
        )
        sub.add_argument("--max-requests", type=int, default=16)
        sub.add_argument("--max-attempts", type=int, default=2)
        sub.add_argument("--timeout", type=float, default=20)
        sub.add_argument("--deadline", type=float, default=60)
        sub.add_argument("--max-cost", type=_decimal, help="Estimated pruning cost limit in USD")
        sub.add_argument(
            "--provider-input-price", type=_decimal, help="USD per million input tokens"
        )
        sub.add_argument("--provider-cached-price", type=_decimal)
        sub.add_argument("--provider-cache-write-price", type=_decimal)
        sub.add_argument("--encoding", help="Explicit tiktoken encoding; requires target price")
        sub.add_argument(
            "--target-input-price", type=_decimal, help="USD per million target tokens"
        )
        if command == "prune":
            sub.add_argument("--output", type=Path, help="Output file; defaults to stdout")
            sub.add_argument("--report", type=Path, help="JSON report without raw text")
            sub.add_argument("--overwrite", action="store_true")
        else:
            sub.add_argument(
                "--include-state", action="store_true", help="Include source text in plan"
            )
    return root


def _provider(args: argparse.Namespace) -> Any:
    if args.provider == "fixture":
        if args.fixture is None:
            raise ConfigurationError("--fixture is required for the fixture provider.")
        return FixtureProvider.from_file(args.fixture)
    prices = None
    if args.provider_input_price is not None:
        prices = PriceSchedule(
            args.provider_input_price,
            cached_input_per_million=args.provider_cached_price,
            cache_write_per_million=args.provider_cache_write_price,
        )
    elif args.provider_cached_price is not None or args.provider_cache_write_price is not None:
        raise ConfigurationError("Cache prices require --provider-input-price.")
    if args.provider == "perplexity":
        model = args.model or "pplx-decider-flash-latest"
        if args.command == "plan":
            return PerplexityDecisionsProvider(model=model, pricing=prices, url=args.endpoint)
        return PerplexityDecisionsProvider.from_env(model=model, pricing=prices, url=args.endpoint)
    model = args.model or "gpt-6-luna"
    if args.command == "plan":
        return OpenAIDecisionsProvider(model=model, pricing=prices, url=args.endpoint)
    return OpenAIDecisionsProvider.from_env(model=model, pricing=prices, url=args.endpoint)


def _validate_destinations(args: argparse.Namespace) -> None:
    destinations = [p for p in (args.output, args.report) if p is not None]
    resolved = [p.resolve() for p in destinations]
    if len(set(resolved)) != len(resolved):
        raise ConfigurationError("Output and report must use different paths.")
    if len(destinations) == 2 and all(path.exists() for path in destinations):
        if destinations[0].samefile(destinations[1]):
            raise ConfigurationError("Output and report cannot refer to the same file.")
    input_path = Path(args.input).resolve() if args.input != "-" else None
    for path, absolute in zip(destinations, resolved, strict=True):
        if input_path == absolute or (
            input_path is not None and path.exists() and input_path.samefile(path)
        ):
            raise ConfigurationError("Output and report cannot overwrite the source file.")
        if path.exists() and (not args.overwrite or not path.is_file()):
            raise ConfigurationError("Destination exists; choose another path or use --overwrite.")
        if not path.parent.is_dir():
            raise ConfigurationError("Destination parent directory does not exist.")


def _write(path: Path, value: str, overwrite: bool) -> None:
    with path.open("w" if overwrite else "x", encoding="utf-8", newline="") as file:
        file.write(value)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command in ("web", "serve") and (
            find_spec("fastapi") is None or find_spec("uvicorn") is None
        ):
            raise ConfigurationError("Install lessiswise[api] to serve the API or browser demo.")
        if args.command == "web":
            from .web import serve

            serve(port=args.port)
            return 0
        if args.command == "serve":
            from .api import serve as serve_api

            serve_kwargs: dict[str, Any] = {
                "backend": args.backend,
                "checkpoint": args.checkpoint,
                "device": args.device,
                "host": args.host,
                "port": args.port,
                "max_in_flight": args.max_in_flight,
                "metrics": args.metrics,
            }
            if args.model is not None:
                serve_kwargs["model"] = args.model
            serve_api(**serve_kwargs)
            return 0
        if args.input == "-":
            text = sys.stdin.read()
        else:
            with Path(args.input).open(encoding="utf-8", newline="") as source:
                text = source.read()
        if args.command == "prune":
            _validate_destinations(args)
        target = None
        if (args.encoding is None) != (args.target_input_price is None):
            raise ConfigurationError(
                "--encoding and --target-input-price must be supplied together."
            )
        if args.encoding is not None:
            target = TargetProfile(TiktokenCounter(args.encoding), args.target_input_price)
        if (
            args.max_word_candidates is not None or args.max_validation_rounds is not None
        ) and args.policy_profile != "word-v1":
            raise ConfigurationError("Word limits require --policy-profile word-v1.")
        if args.policy_profile == "word-v1":
            from dataclasses import replace

            policy = PruningPolicy.word_pruning(
                delete_threshold=args.delete_threshold
                if args.delete_threshold is not None
                else (0.7 if args.remove_contact_details or args.remove_boilerplate else 0.5),
                retain_threshold=args.retain_threshold
                if args.retain_threshold is not None
                else 0.5,
                on_provider_error="raise" if args.strict else "keep",
                preserve_tone=args.preserve_tone,
                remove_boilerplate=args.remove_boilerplate,
                remove_contact_details=args.remove_contact_details,
            )
            policy = replace(
                policy,
                max_word_candidates=args.max_word_candidates
                if args.max_word_candidates is not None
                else 512,
                max_validation_rounds=args.max_validation_rounds
                if args.max_validation_rounds is not None
                else 8,
            )
            if args.mode != "preserve-facts":
                raise ConfigurationError("word-v1 currently supports preserve-facts mode.")
            if args.max_output_tokens is not None:
                raise ConfigurationError("--max-output-tokens requires --policy-profile model-v1.")
        elif args.policy_profile == "model-v1":
            selected_mode: Literal["preserve_facts", "task_focused"] = (
                "task_focused" if args.mode == "task-focused" else "preserve_facts"
            )
            granularity_val: Literal["sentence", "paragraph", "two_stage"] | None = (
                "two_stage" if args.granularity == "two-stage" else args.granularity
            )
            if (
                selected_mode == "task_focused"
                or args.max_output_tokens is not None
                or args.thorough
                or granularity_val not in (None, "sentence")
                or args.window_chars is not None
            ):
                cleanup_kwargs: dict[str, Any] = {
                    "mode": selected_mode,
                    "thorough": args.thorough,
                    "granularity": granularity_val,
                    "passage_threshold": args.delete_threshold,
                    "on_provider_error": "raise" if args.strict else "keep",
                    "preserve_tone": args.preserve_tone,
                    "remove_boilerplate": args.remove_boilerplate,
                    "remove_contact_details": args.remove_contact_details,
                    "max_output_tokens": args.max_output_tokens,
                    "min_keep_probability": args.min_keep_probability,
                }
                if args.window_chars is not None:
                    cleanup_kwargs["window_chars"] = args.window_chars
                policy = PruningPolicy.cleanup(**cleanup_kwargs)
            else:
                policy = PruningPolicy.model_driven(
                    delete_threshold=args.delete_threshold
                    if args.delete_threshold is not None
                    else (0.7 if args.remove_contact_details else 0.5),
                    retain_threshold=args.retain_threshold
                    if args.retain_threshold is not None
                    else 0.5,
                    on_provider_error="raise" if args.strict else "keep",
                    preserve_tone=args.preserve_tone,
                    remove_boilerplate=args.remove_boilerplate,
                    remove_contact_details=args.remove_contact_details,
                )
        else:
            if args.remove_contact_details:
                raise ConfigurationError("--remove-contact-details requires model-v1 or word-v1.")
            if args.remove_boilerplate:
                raise ConfigurationError("--remove-boilerplate requires model-v1 or word-v1.")
            if args.max_output_tokens is not None:
                raise ConfigurationError("--max-output-tokens requires --policy-profile model-v1.")
            policy = PruningPolicy(
                mode=args.mode.replace("-", "_"),
                delete_threshold=args.delete_threshold
                if args.delete_threshold is not None
                else 0.98,
                retain_threshold=args.retain_threshold
                if args.retain_threshold is not None
                else 0.02,
                on_provider_error="raise" if args.strict else "keep",
                preserve_tone=args.preserve_tone,
            )
        limits = ExecutionLimits(
            max_provider_requests=args.max_requests,
            max_attempts_per_batch=args.max_attempts,
            timeout_seconds=args.timeout,
            deadline_seconds=args.deadline,
            max_estimated_cost_usd=args.max_cost,
        )
        with Pruner(_provider(args), policy=policy, limits=limits, target=target) as pruner:
            if args.command == "plan":
                plan = pruner.plan(text, goal=args.goal, protected_ranges=tuple(args.protect))
                sys.stdout.write(
                    json.dumps(
                        plan.to_dict(include_state=args.include_state),
                        indent=2,
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                return 0
            result = pruner.prune(text, goal=args.goal, protected_ranges=tuple(args.protect))
        report = json.dumps(result.to_dict(include_text=False), indent=2, ensure_ascii=True) + "\n"
        if args.output is None:
            sys.stdout.write(result.text)
        else:
            _write(args.output, result.text, args.overwrite)
        if args.report is not None:
            _write(args.report, report, args.overwrite)
        if result.status == "fallback":
            print(f"liw: retained original after {result.reason}", file=sys.stderr)
        for warning in result.warnings:
            print(f"liw: {warning}", file=sys.stderr)
        return 0
    except (ConfigurationError, ValidationError, OSError, UnicodeError) as error:
        # Configuration errors are controlled messages; filesystem diagnostics omit file content.
        print(f"liw: {error}", file=sys.stderr)
        return 2
    except LessIsWiseError as error:
        print(f"liw: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
