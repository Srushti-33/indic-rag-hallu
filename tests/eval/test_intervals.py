import numpy as np
import pytest

from indichallu.eval import intervals
from indichallu.eval.intervals import group_bootstrap


def test_same_seed_reproducibility():
    records = [1, 1, 0, 0, 0, 1]
    groups = ["A", "A", "A", "B", "B", "C"]

    def metric_fn(rs):
        return float(np.mean(rs))

    result1 = group_bootstrap(records, groups, metric_fn, seed=13)

    result2 = group_bootstrap(records, groups, metric_fn, seed=13)

    assert result1["ci"] is not None
    assert result1["ci"] == result2["ci"]


def test_constant_metric():
    records = [1, 1, 1, 1, 1, 1]
    groups = ["A", "A", "A", "B", "B", "C"]

    def metric_fn(rs):
        return float(np.mean(rs))

    result = group_bootstrap(records, groups, metric_fn)

    assert result["value"] == 1.0
    assert result["ci"] == [1.0, 1.0]
    assert result["dropped"] == 0


def test_groups_sampled_together():
    records = ["A1", "A2", "B1", "B2"]
    groups = ["A", "A", "B", "B"]

    observed_samples = []

    def metric_fn(rs):
        observed_samples.append(list(rs))
        return 1.0

    group_bootstrap(records, groups, metric_fn, n_boot=100)

    assert len(observed_samples) == 101

    for sample in observed_samples:
        assert len(sample) == 4
        assert sample.count("A1") == sample.count("A2")
        assert sample.count("B1") == sample.count("B2")

    assert any(
        (sample.count("A1") == 2 and sample.count("B1") == 0)
        or (sample.count("B1") == 2 and sample.count("A1") == 0)
        for sample in observed_samples[1:]
    )


def test_too_many_dropped_samples():
    records = [0, 1]
    groups = ["A", "B"]

    calls = 0

    def metric_fn(rs):
        nonlocal calls
        calls += 1

        if calls == 1:
            return 0.5

        return None

    result = group_bootstrap(records, groups, metric_fn, n_boot=100)

    assert result["value"] == 0.5
    assert result["ci"] is None
    assert result["dropped"] == 100


def test_empty_records():
    records = []
    groups = []

    with pytest.raises(ValueError):
        group_bootstrap(records, groups, lambda rs: 1.0)


def test_mismatched_lengths():
    records = [1, 0, 1]
    groups = ["A", "B"]

    with pytest.raises(ValueError):
        group_bootstrap(records, groups, lambda rs: 1.0)


@pytest.mark.parametrize(
    "n_dropped, expected_ci",
    [
        (0, [1.0, 1.0]),
        (1, [1.0, 1.0]),
        (2, None),
    ],
)
def test_dropped_threshold(n_dropped, expected_ci):
    records = [1, 1]
    groups = ["A", "B"]

    calls = 0

    def metric_fn(rs):
        nonlocal calls
        calls += 1

        if 2 <= calls <= n_dropped + 1:
            return None

        return 1.0

    result = group_bootstrap(records, groups, metric_fn, n_boot=100)

    assert result["dropped"] == n_dropped
    assert result["ci"] == expected_ci


def test_dropped_threshold_from_config(tmp_path, monkeypatch):
    config_path = tmp_path / "intervals.yaml"
    config_path.write_text(
        "max_dropped_fraction: 0.02\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(intervals, "CONFIG_PATH", config_path)

    calls = 0

    def metric_fn(rs):
        nonlocal calls
        calls += 1

        if 2 <= calls <= 3:
            return None

        return 1.0

    result = group_bootstrap([1, 1], ["A", "B"], metric_fn, n_boot=100)

    assert result["dropped"] == 2
    assert result["ci"] == [1.0, 1.0]
