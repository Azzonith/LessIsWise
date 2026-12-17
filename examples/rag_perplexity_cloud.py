"""Drop-in RAG context pruning with Perplexity Cloud Decisions Flash.

Requires:
    pip install "lessiswise[perplexity,tokens]"
    export PERPLEXITY_API_KEY="pplx-..."

Run:
    python examples/rag_perplexity_cloud.py
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

from lessiswise import (
    AsyncPruner,
    PriceSchedule,
    PruningPolicy,
    TargetProfile,
    TiktokenCounter,
    prepare_rag_context,
)
from lessiswise.providers import PerplexityDecisionsProvider

RETRIEVED_CHUNKS = [
    "Doc 1 — Office Catering\n"
    "The cafeteria menu rotates every Monday. Espresso machines are cleaned at 16:00.",
    "Doc 2 — Auth Service Runbook\n"
    "Production OAuth tokens signed by auth-prod-02 expire after 15 minutes. "
    "If Redis session cache latency exceeds 250ms, token refresh returns HTTP 503.",
    "Doc 3 — Holiday Schedule\n"
    "The Munich and Prague offices are closed on May 1. Submit PTO requests two weeks ahead.",
    "Doc 4 — Redis Failover Guide\n"
    "When redis-cache-01 latency spikes above 250ms, run `redis-cli --cluster failover` "
    "on replica redis-cache-02 and verify p99 drops below 20ms.",
]


async def main() -> None:
    question = "Why is token refresh returning HTTP 503 and how do we mitigate it?"
    # Reuse an ID when two chunks come from the same retrieved document.
    ids = ("catering", "auth-runbook", "holidays", "redis-guide")
    context, source_ids = prepare_rag_context(zip(ids, RETRIEVED_CHUNKS, strict=True))

    provider = PerplexityDecisionsProvider.from_env(pricing=PriceSchedule(Decimal("0.01")))
    policy = PruningPolicy.for_goal(granularity="adaptive", min_sources=2)
    target = TargetProfile(TiktokenCounter("o200k_base"), Decimal("2.50"))

    async with AsyncPruner(provider, policy=policy, target=target) as pruner:
        result = await pruner.prune(
            context,
            source_ids=source_ids,
            goal=f"Keep only facts needed to answer: {question}",
            max_output_tokens=200,
        )

    print("=== Pruned RAG Context (verbatim) ===")
    print(result.text)
    print("\n=== Metrics ===")
    print(f"Status:            {result.status}")
    print(f"Char reduction:    {result.stats.character_reduction:.1%}")
    if adaptive := result.provenance.get("coverage", {}).get("adaptive"):
        print("Retained sources", adaptive["retained_source_ids"])
        print("Rescued at paragraph selection", adaptive["rescued_source_ids"])
    print(f"Source map spans:  {len(result.source_map)}")
    print(f"Pruner cost (USD): ${result.cost.pruning_usd}")
    print(f"Est. net saving:   ${result.cost.estimated_net_input_saving_usd}")


if __name__ == "__main__":
    asyncio.run(main())
