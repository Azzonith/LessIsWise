"""Flash v1.3 protocol and scalar/slot mapping without loading the model."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from lessiswise.models import DecisionRequest, Question
from lessiswise.providers.flash import (
    FlashScoringProvider,
    FlashV13Isolated,
    FlashV13IsolatedProvider,
)


def sample_request(instructions="Classify the selected span."):
    return DecisionRequest(
        json.dumps(
            {
                "original": "Case detail. Hello!",
                "edits": [
                    {
                        "id": "p1",
                        "selected": "Hello!",
                        "after": "Case detail.",
                        "assessment": "passage_role_edit",
                    }
                ],
            }
        ),
        tuple(
            Question(
                f"p1.role{i}", "p1", "filler", instructions, ("needed", "expendable", "review"), i
            )
            for i in range(3)
        ),
    )


class FakeJoint:
    last_profile = {"decode_calls": 1}

    def score_joint(self, context, questions):
        assert context.count("Case detail.") == 1
        assert len(questions) == 1
        assert questions[0]["categorical"]
        return [[0.1, 0.8, 0.1]], 123


def test_shared_categorical_distribution_maps_back_to_every_scalar_readout():
    class FlashProvider(FlashScoringProvider):
        model = "flash-test"

    provider = FlashProvider(FakeJoint())
    response = provider.evaluate(sample_request(), timeout=10, max_response_bytes=1000)
    assert response.answers == {"p1.role0": 0.1, "p1.role1": 0.8, "p1.role2": 0.1}
    assert response.usage.decision_slots == response.usage.model_evaluations == 1
    assert response.usage.output_tokens == 0
    assert response.usage.input_tokens == 123


def test_optional_batch_trace_records_sizes_and_restores_forward(monkeypatch):
    memory = SimpleNamespace(memory_allocated=lambda _: 1024, memory_reserved=lambda _: 2048)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=memory))
    native = FlashV13Isolated.__new__(FlashV13Isolated)

    def forward(chunks):
        if not chunks:
            raise ValueError("empty pack")
        return [[0.9, 0.1]]

    fast = SimpleNamespace(forward=forward)
    native.decider = SimpleNamespace(fast=fast, device="cuda:1")
    with pytest.raises(ValueError, match="empty pack"), native.trace_batches() as batches:
        assert fast.forward([SimpleNamespace(length=100, segments=[64, 36])]) == [[0.9, 0.1]]
        fast.forward([])

    assert fast.forward is forward
    [batch] = batches
    assert batch.pop("seconds") >= 0
    assert batch == {
        "sequence_tokens": [100],
        "state_tokens": [64],
        "allocated_bytes": 1024,
        "reserved_bytes": 2048,
    }


def test_flash_v13_isolated_submits_one_state_with_all_questions():
    native = FlashV13Isolated.__new__(FlashV13Isolated)

    def decide(request):
        assert request == {
            "state": "Original VPN report",
            "questions": {
                "0": {"instructions": "Keep?", "type": "noul"},
                "1": {
                    "instructions": "System?",
                    "type": "choice",
                    "criteria": {"VPN": None, "Email": None},
                },
            },
        }
        return {
            "answers": {"0": {"noul": 0.75}, "1": {"probabilities": {"Email": 0.1, "VPN": 0.9}}},
            "usage": {"input_tokens": 50, "sequences": 1},
        }

    native.decider = SimpleNamespace(decide=decide)
    vectors, tokens = native.score_joint(
        "Original VPN report",
        [
            {"instructions": "Keep?", "options": ["no", "yes"], "categorical": False},
            {"instructions": "System?", "options": ["VPN", "Email"], "categorical": True},
        ],
    )
    assert vectors == [[0.25, 0.75], [0.9, 0.1]]
    assert tokens == 50
    assert native.last_profile["decode_calls"] == 1


def test_flash_v13_estimator_reuses_chunks_and_defers_splitting_to_the_encoder():
    encoded_contexts = []
    encoded_questions = []
    overflows = []

    def context(request):
        encoded_contexts.append(request["state"])
        return SimpleNamespace(input_ids=range(7))

    def question_ids(question):
        encoded_questions.append(question)
        return range(3)

    def estimate_tokens(state, questions):
        overflows.append((state, questions))
        return 17

    native = SimpleNamespace(
        model="pplx-decider-flash-v1.3-BF16-isolated",
        decider=SimpleNamespace(
            encoder=SimpleNamespace(context=context, question_ids=question_ids), max_length=10
        ),
        question=FlashV13Isolated.question,
        estimate_tokens=estimate_tokens,
    )
    provider = FlashV13IsolatedProvider(native)
    request = sample_request()
    try:
        assert provider.capabilities.max_context_tokens == 10
        assert provider.capabilities.max_request_tokens == 10
        assert provider.estimate_request_tokens(request) == 10
        assert provider.estimate_request_tokens(sample_request("Keep the selected span?")) == 10
        assert provider.estimate_request_tokens(request) == 10
        assert len(encoded_contexts) == 1
        assert len(encoded_questions) == 2
        assert encoded_questions[0]["criteria"] == {
            "needed": None,
            "expendable": None,
            "review": None,
        }
        assert not overflows

        native.decider.max_length = 9
        assert provider.estimate_request_tokens(request) == 10
        assert not overflows

        native.decider.max_length = 10
        other = sample_request("Keep the selected span?")
        combined = DecisionRequest(
            request.state,
            request.questions + tuple(replace(q, name=f"{q.name}.other") for q in other.questions),
        )
        assert provider.estimate_request_tokens(combined) == 17
        assert len(overflows) == 1
        assert overflows[0][0] == encoded_contexts[0]
        assert len(overflows[0][1]) == 2
    finally:
        provider.close()

    assert provider._context_tokens.cache_info().currsize == 0
    assert provider._question_tokens.cache_info().currsize == 0
