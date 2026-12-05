from pathlib import Path

import pytest

from benchmarks.legacy import LlamaCppProvider
from lessiswise import ConfigurationError, Pruner, PruningPolicy


def test_historical_checkpoint_preserves_its_pinned_readout_settings():
    root = Path(__file__).resolve().parents[1]
    large = LlamaCppProvider.from_profile(root / "benchmarks/legacy/decider-4b-profile.json")
    assert large.prompt_format == "decider-plain-v1"
    assert large.temperature == 2.795
    assert large.base_url.endswith(":8089")
    assert Pruner(large, policy=PruningPolicy.model_driven()).plan("A fact.").requests


def test_chat_readouts_are_outside_the_decision_provider_contract():
    with pytest.raises(ConfigurationError):
        LlamaCppProvider(prompt_format="qwen3.5-chat-v1")
