from pathlib import Path

import pytest

from lesswise import ConfigurationError, Pruner, PruningPolicy
from lesswise.providers import LlamaCppProvider


def test_decision_checkpoints_use_their_own_pinned_readout_settings():
    root = Path(__file__).resolve().parents[1]
    small = LlamaCppProvider.from_profile(root / "local/llama-profile.json")
    large = LlamaCppProvider.from_profile(root / "local/decider-4b-profile.json")
    assert small.prompt_format == large.prompt_format == "decider-plain-v1"
    assert small.temperature == 1.03
    assert large.temperature == 2.795
    assert small.base_url.endswith(":8087")
    assert large.base_url.endswith(":8089")
    assert Pruner(large, policy=PruningPolicy.model_driven()).plan("A fact.").requests


def test_chat_readouts_are_outside_the_decision_provider_contract():
    with pytest.raises(ConfigurationError):
        LlamaCppProvider(prompt_format="qwen3.5-chat-v1")
