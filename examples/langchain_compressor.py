"""Minimal drop-in adapters for LangChain and LlamaIndex RAG pipelines.

Copy either class directly into your project. LessIsWise stays zero-dependency on
orchestration frameworks; install whichever framework you already use.

Requires:
    pip install "lessiswise[perplexity]"
    export PERPLEXITY_API_KEY="pplx-..."
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lessiswise import Pruner, PruningPolicy
from lessiswise.providers import PerplexityDecisionsProvider


class LessIsWiseCompressor:
    """Drop-in RAG compressor compatible with LangChain's compress_documents() interface.

    Joins retrieved chunks into one multi-paragraph context so the Decider sees
    cross-document multi-hop links in a single pass, then returns only retained verbatim
    slices with provenance metadata.
    """

    def __init__(
        self,
        *,
        granularity: str = "paragraph",
        max_output_tokens: int | None = None,
        provider: Any | None = None,
    ) -> None:
        self._provider = provider or PerplexityDecisionsProvider.from_env()
        self._policy = PruningPolicy.for_goal(
            granularity=granularity,  # type: ignore[arg-type]
            max_output_tokens=max_output_tokens,
        )

    def compress_documents(
        self,
        documents: Sequence[Any],
        query: str,
    ) -> list[Any]:
        """Accepts LangChain `Document` objects (or any object with `.page_content`)."""
        if not documents:
            return []
        joined = "\n\n".join(doc.page_content.strip() for doc in documents if doc.page_content)
        with Pruner(self._provider, policy=self._policy) as pruner:
            result = pruner.prune(
                joined,
                goal=f"Keep only facts needed to answer: {query}",
            )
        if not result.text.strip():
            return []
        # Return one consolidated verbatim Document carrying provenance stats.
        first_cls = type(documents[0])
        return [
            first_cls(
                page_content=result.text,
                metadata={
                    "lessiswise_status": str(result.status),
                    "lessiswise_char_reduction": round(result.stats.character_reduction, 4),
                    "lessiswise_source_spans": len(result.source_map),
                },
            )
        ]


class LessIsWiseNodePostprocessor:
    """Drop-in postprocessor compatible with LlamaIndex `_postprocess_nodes()`."""

    def __init__(
        self,
        *,
        granularity: str = "paragraph",
        max_output_tokens: int | None = None,
        provider: Any | None = None,
    ) -> None:
        self._provider = provider or PerplexityDecisionsProvider.from_env()
        self._policy = PruningPolicy.for_goal(
            granularity=granularity,  # type: ignore[arg-type]
            max_output_tokens=max_output_tokens,
        )

    def postprocess_nodes(self, nodes: Sequence[Any], query_str: str) -> list[Any]:
        """Accepts LlamaIndex `NodeWithScore` objects (with `.node.get_content()`)."""
        if not nodes:
            return []
        joined = "\n\n".join(n.node.get_content().strip() for n in nodes)
        with Pruner(self._provider, policy=self._policy) as pruner:
            result = pruner.prune(
                joined,
                goal=f"Keep only facts needed to answer: {query_str}",
            )
        if not result.text.strip():
            return []
        top = nodes[0]
        top.node.set_content(result.text)
        return [top]
