"""Frozen publisher-format fixtures and scalar/slot mapping; no model required."""

import json
from pathlib import Path

import pytest

from benchmarks.pplx_flash import JointNative, PplxFlashProvider, render_joint
from lesswise.errors import ConfigurationError
from lesswise.models import DecisionRequest, Question

METADATA = {
    "pplx_decider.codes": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "pplx_decider.marker": "<|fim_suffix|>",
    "pplx_decider.escape_tokens": [
        "<|vision_start|>",
        "<|audio_start|>",
        "<|vision_end|>",
        "<|fim_suffix|>",
        "<|audio_pad|>",
        "<|endoftext|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|audio_end|>",
        "<|im_end|>",
    ],
}


@pytest.mark.parametrize(
    "fixture",
    json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "benchmarks/datasets/pplx-protocol-reference-v1.json"
        ).read_text(encoding="utf-8")
    ),
)
def test_joint_text_matches_frozen_publisher_template_and_special_token_escape(fixture):
    request = fixture["request"]
    questions = [
        {
            "instructions": q["instructions"],
            "options": list(q["criteria"]) if q["type"] == "choice" else ["no", "yes"],
            "categorical": q["type"] == "choice",
        }
        for q in request["questions"].values()
    ]
    assert render_joint(request["state"], questions, METADATA) == fixture["text"]
    assert fixture["text"].count("<|fim_suffix|>") == len(questions)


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
    provider = PplxFlashProvider(FakeJoint())
    response = provider.evaluate(sample_request(), timeout=10, max_response_bytes=1000)
    assert response.answers == {"p1.role0": 0.1, "p1.role1": 0.8, "p1.role2": 0.1}
    assert response.usage.decision_slots == response.usage.model_evaluations == 1
    assert response.usage.output_tokens == 0
    assert response.usage.input_tokens == 123


def test_shared_policy_is_added_only_to_the_explicit_compact_experiment():
    provider = PplxFlashProvider(FakeJoint(), shared_policy={"length_target": "none"})
    regular, _ = provider.wire(sample_request())
    compact, _ = provider.wire(sample_request("Using the supplied cleanup policy, keep this span?"))
    assert "length_target" not in regular["context"]
    assert compact["context"].count('"length_target": "none"') == 1
    assert compact["context"].endswith(regular["context"])


@pytest.mark.parametrize(
    ("ids", "questions", "size", "error"),
    [
        ([1, 99], [], 512, "question limit"),
        ([1, 99, 99], [{}], 512, "markers"),
        ([1, 99], [{}], 1, "context"),
    ],
)
def test_joint_preflight_rejects_unsupported_requests_without_truncating(
    ids, questions, size, error
):
    native = JointNative.__new__(JointNative)
    native.max_slots = 256
    native.context_size = size
    native.marker_id = 99
    native.metadata = METADATA
    native.tokenize = lambda text: ids
    questions = [
        {"instructions": "Keep?", "options": ["no", "yes"], "categorical": False} for _ in questions
    ]
    with pytest.raises(ConfigurationError, match=error):
        native.encode("source", questions)
