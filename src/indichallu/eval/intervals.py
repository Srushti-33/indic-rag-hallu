"""Group bootstrap confidence intervals for evaluation metrics."""

import numpy as np


def group_bootstrap(
    records,
    groups,
    metric_fn,
    n_boot=2000,
    level=0.95,
    seed=13,
) -> dict:
    """Estimate a metric's confidence interval by resampling whole groups."""

    # 1. Validate inputs
    if len(records) == 0:
        raise ValueError("Records must not be empty")

    if len(records) != len(groups):
        raise ValueError("Records and groups differ in length")

    # 2. Calculate the original metric
    value = metric_fn(list(records))

    # 3. Group records by their identifiers
    grouped_records = {}

    for record, group in zip(records, groups, strict=True):
        if group not in grouped_records:
            grouped_records[group] = []

        grouped_records[group].append(record)

    group_ids = list(grouped_records)

    # 4. Initialise bootstrap variables
    rng = np.random.default_rng(seed)
    bootstrap_scores = []
    dropped = 0

    # 5. Perform bootstrap sampling
    for _ in range(n_boot):
        sampled_indices = rng.integers(0, len(group_ids), size=len(group_ids))

        bootstrap_records = []

        for index in sampled_indices:
            group = group_ids[index]
            bootstrap_records.extend(grouped_records[group])

        score = metric_fn(bootstrap_records)

        if score is None:
            dropped += 1
        else:
            bootstrap_scores.append(score)

    # 6. Calculate the percentile confidence interval
    ci = None

    if bootstrap_scores and dropped <= 0.01 * n_boot:
        alpha = 1 - level

        lower = (alpha / 2) * 100
        upper = (1 - alpha / 2) * 100

        ci = np.percentile(bootstrap_scores, [lower, upper]).tolist()

    # 7. Return the results
    return {
        "value": value,
        "ci": ci,
        "level": level,
        "n": len(records),
        "groups": len(group_ids),
        "n_boot": n_boot,
        "dropped": dropped,
    }
