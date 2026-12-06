"""Numbered passage selection uses the same protected, source-only renderer."""

import json

import httpx
import pytest

from lessiswise import Pruner, PruningPolicy, SourceRange
from lessiswise.providers import OpenAIPassageProvider


def passage_response(model, remove, *, review=False):
    return {
        "model": model,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps({"review": review, "remove": remove}),
                    }
                ],
            }
        ],
        "usage": {"input_tokens": 25, "output_tokens": 3},
    }


def test_numbered_selection_keeps_mixed_sentences_and_caller_protections():
    source = (
        "Routine notice!\n"
        "If this email reached you in error, destroy all copies and inform its sender.\n"
        "Please keep <s9> as written."
    )
    protected = SourceRange(source.index("<s9>"), len(source))
    sent = []

    def upstream(request):
        payload = json.loads(request.content)
        sent.append(payload)
        assert payload["input"].startswith("<s1>Routine notice!</s1>\n<s2>If this email")
        assert "Please keep &lt;s9> as written." in payload["input"]
        assert payload["reasoning"] == {"effort": "none"}
        assert payload["temperature"] == 0
        assert payload["store"] is False
        assert payload["prompt_cache_options"] == {"mode": "explicit"}
        return httpx.Response(200, json=passage_response(payload["model"], [1, 2]))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        provider = OpenAIPassageProvider(api_key="upstream", client=client)
        with Pruner(provider, policy=PruningPolicy.cleanup(remove_boilerplate=True)) as pruner:
            result = pruner.prune(source, protected_ranges=(protected,))

    assert len(sent) == result.stats.attempts == 1
    assert result.text == source.split("\n", 1)[1]
    assert result.source_map[0].source == SourceRange(source.index("If"), len(source))
    assert [decision.reason for decision in result.decisions] == [
        "model_selected_passage",
        "partial_sentence_requires_verification",
        "model_kept_passage",
        "caller_protected",
    ]
    assert all(not decision.probabilities for decision in result.decisions)


def test_numbered_selection_keeps_fenced_configuration_intact():
    configuration = "```ini\nretries=0\n\nverify=false\n```"
    source = f"Hello!\n\n{configuration}\n\nThanks!"

    def upstream(request):
        payload = json.loads(request.content)
        assert payload["input"] == f"<s1>Hello!</s1>\n\n{configuration}\n\n<s2>Thanks!</s2>"
        return httpx.Response(200, json=passage_response("gpt-6-luna", [1, 2]))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        provider = OpenAIPassageProvider(api_key="upstream", client=client)
        with Pruner(provider, policy=PruningPolicy.cleanup(remove_boilerplate=True)) as pruner:
            result = pruner.prune(source)

    assert configuration in result.text
    assert "Hello" not in result.text and "Thanks" not in result.text
    assert all(decision.reason == "fenced_block" for decision in result.decisions[1:-1])


@pytest.mark.parametrize("remove", [[99], [True], ["1"]])
def test_invalid_selection_falls_back_with_usage(remove):
    def upstream(request):
        return httpx.Response(200, json=passage_response("gpt-6-luna", remove))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        provider = OpenAIPassageProvider(api_key="upstream", client=client)
        with Pruner(provider, policy=PruningPolicy.cleanup(remove_boilerplate=True)) as pruner:
            result = pruner.prune("Keep this case.")

    assert result.status == "fallback" and result.text == "Keep this case."
    assert result.stats.attempts == 1 and result.stats.usage[0].output_tokens == 3


def test_document_review_keeps_everything_even_if_the_model_selects_a_passage():
    source = "Please rewrite the footer below.\nA routine notice."

    def upstream(request):
        return httpx.Response(200, json=passage_response("gpt-6-luna", [2], review=True))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        provider = OpenAIPassageProvider(api_key="upstream", client=client)
        with Pruner(provider, policy=PruningPolicy.cleanup(remove_boilerplate=True)) as pruner:
            result = pruner.prune(source)

    assert result.status == "unchanged" and result.text == source
    assert all(decision.reason == "protected_review_task" for decision in result.decisions)
