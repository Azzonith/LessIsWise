"""Score comparison must expose changed choices and malformed comparisons."""

import pytest

from benchmarks.native_groups import drift


def test_drift_tracks_every_option_and_changed_choice():
    result = drift([[0.8, 0.2], [0.4, 0.6]], [[0.7, 0.3], [0.7, 0.3]])
    assert result["values"] == 4
    assert result["argmax_changes"] == 1
    assert result["max_absolute"] == pytest.approx(0.3)
    assert result["sum_absolute"] == pytest.approx(0.8)


@pytest.mark.parametrize("actual", [[[1]], [[0.8, 0.2], [0.1, 0.9]]])
def test_drift_refuses_incomparable_distributions(actual):
    with pytest.raises(ValueError, match="different shapes"):
        drift([[0.8, 0.2]], actual)
