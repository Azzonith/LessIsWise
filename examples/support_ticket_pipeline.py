"""Clean noisy support tickets before sending to any downstream LLM.

Demonstrates:
- Built-in GOALS["support_ticket"] preset
- Unconditional protected_ranges (e.g. a ticket ID that must never be dropped)
- Strict token-budget fitting with max_output_tokens

Requires:
    pip install "lessiswise[perplexity]"
    export PERPLEXITY_API_KEY="pplx-..."
"""

from __future__ import annotations

from lessiswise import GOALS, Pruner, PruningPolicy, SourceRange
from lessiswise.providers import PerplexityDecisionsProvider

TICKET_EMAIL = """Ticket: INC-48219
Hello Support Team! Hope everyone is having a great week!

We moved to a new floor last week and the coffee machine is finally working again.

Every night at 02:30 UTC, SRV-BACKUP-03 freezes for 15 minutes and Veeam Backup & Replication
v12.1 loses connection to NAS-BACKUP-02 with "Repository connection lost." This has happened
for 9 consecutive nights despite restarting VBR services.

Personal contact: Michael Anderson, +1 (555) 014-8293, michael.anderson@example.com.

Also, can anyone recommend a quiet mechanical keyboard?

Best regards,
Michael
Confidentiality Notice: Please consider the environment before printing this email.
"""


def main() -> None:
    ticket_id = "Ticket: INC-48219"
    protected = (SourceRange(0, len(ticket_id)),)

    with Pruner(
        PerplexityDecisionsProvider.from_env(),
        policy=PruningPolicy.for_goal(max_output_tokens=120),
    ) as pruner:
        result = pruner.prune(
            TICKET_EMAIL,
            goal=GOALS["support_ticket"],
            protected_ranges=protected,
        )

    print("=== Cleaned Ticket ===")
    print(result.text)
    print(f"\nReduction: {result.stats.character_reduction:.1%} | Status: {result.status}")


if __name__ == "__main__":
    main()
